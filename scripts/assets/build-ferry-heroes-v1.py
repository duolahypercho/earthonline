"""Build the 7 true-4K Ferry Building Corridor & Interior hero GLBs (v1, 4K PBR + semantic shader tags).

Usage (headless, Blender 5.3.0):
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
      --python scripts/assets/build-ferry-heroes-v1.py -- \\
      [kind ...] [--pbr-dir DIR] [--interior-pbr-dir DIR] [--renders DIR] [--no-build]

Assets built into public/assets/street-props/:
  1. ferryGreatSeal-v1.glb       - 1898 2F Grand Nave circular State of California Great Seal
                                   Venetian marble terrazzo mosaic medallion (5.55 m diam,
                                   0.014 m thick, subtle beveled cast-bronze outer rim;
                                   <= 2,200 tris).
  2. ferryMarketStall-v1.glb     - 1F Great Nave artisan marketplace stall alcove hero kit
                                   (3.80 m W x 1.35 m D x 2.65 m H; walnut/Carrara marble
                                   counter, 2-group chrome espresso machine, brass/glass pastry
                                   vitrine with sourdough & croissants, California flower display,
                                   cheese & wine oak shelves, twin menu chalkboards, double-sided
                                   hanging enamel/bronze merchant blade signs, crackle-glazed
                                   emerald/cream subway tile backsplash & brass trim, folded
                                   riveted gunmetal-steel perforated lattice gate wings;
                                   <= 5,500 tris).
  3. ferryDeparturesSign-v1.glb  - Central Crossing overhead double-sided hanging dark-bronze
                                   amber-LED `FERRY DEPARTURES - GATES B C E F G` board
                                   (4.80 m W x 0.24 m D x 1.25 m H including ceiling suspension
                                   rods; anti-glare matte `:emissive-glass` amber LED schedule
                                   display on both sides; <= 1,800 tris).
  4. ferryBayPatio-v1.glb        - Bayfront East Pier weathered cedar waterfront dining pergola
                                   (5.20 m W x 3.20 m D x 2.75 m H; cedar frame & rafters,
                                   navy/cream striped Sunbrella market umbrella & valance,
                                   2 bistro tables & 4 slatted chairs, tall brushed-stainless
                                   patio heater, coastal-weathered aluminum `FERRY PLAZA /
                                   GATES B-G` double-sided wayfinding sign; <= 5,500 tris).
  5. ferryBronzePlaque-v1.glb    - Ornate 1898 cast-bronze historic landmark plaque with verdigris
                                   crevices & carved Beaux-Arts Colusa sandstone rosette/dentil
                                   plinth surround (1.15 m W x 0.10 m D x 0.85 m H; <= 900 tris).
  6. ferryGourmetCounter-v1.glb  - 1F Great Nave honey-oak & Carrara marble gourmet bakery and
                                   espresso counter alcove (3.70 m W x 1.40 m D x 2.85 m H;
                                   vertical golden honey-oak slatted base, bronze toe-kick &
                                   brass footrail, Carrara marble countertop, open-front brass &
                                   low-iron glass pastry vitrine with tiered sourdough/croissant/
                                   tart/cheese shelves, brushed stainless dual-group espresso
                                   machine & conical hopper grinder, white ceramic subway-tile
                                   wall + framed `BAY BAKERY & ESPRESSO` slate chalkboard, warm
                                   honey-oak gourmet pantry shelving, dark-bronze canopy rail &
                                   recessed brass soffit spotlights; <= 5,500 tris).
  7. ferryBistroSet-v1.glb       - 1F Great Nave Parisian woven French rattan bistro dining set
                                   with companion A-frame chalkboard menu stand (1.55 m W x
                                   1.32 m D x 1.10 m H; veined Carrara marble square cafe table
                                   with brass rim & cast-iron pedestal, glass flower vase with
                                   sunlit yellow daisy bouquet, twin porcelain espresso cups on
                                   saucers, two curved honey-oak bentwood & woven rattan bistro
                                   chairs, double-sided `FERRY BUILDING MARKETPLACE` walnut
                                   A-frame chalkboard menu stand; <= 4,500 tris).

Provenance manifest updated alongside the GLBs (preserving existing entries untouched):
  public/assets/street-props/embarcadero-props-v1.provenance.json

Frame convention (matches embarcadero-props-v1 and eo-render props_lib.rs):
  glTF Y-up, metres, scale 1.0, origin at ground/seat center y = 0.0,
  +X along frontage/bay width, -Z toward front viewer/walkway/bay, +Z toward back.
  Each GLB embeds ONE shared 4K (4096x4096) baseline JPEG PBR triple reused across all
  semantic material slots: albedo (sRGB), OpenGL +Y tangent-space normal, and ORM
  (R=AO, G=roughness, B=metalness). Bare-metal/iron materials carry explicit
  `metallicFactor = 1.0` (ORM-driven), dielectrics carry `metallicFactor = 0.0`.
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
OUT_PROV = os.path.join(OUT_DIR, 'embarcadero-props-v1.provenance.json')

DEFAULT_PBR_DIR = os.environ.get(
    'NANO_BANANA_PBR_DIR',
    '/Users/ziwenxu/.gemini/antigravity/brain/de379d5f-893f-4ae5-b73c-f8f8d893918b/scratch/ferry-corridor-audit/nano-banana-pbr',
)
DEFAULT_INTERIOR_PBR_DIR = os.environ.get(
    'NANO_BANANA_INTERIOR_DIR',
    '/Users/ziwenxu/.gemini/antigravity/brain/de379d5f-893f-4ae5-b73c-f8f8d893918b/scratch/ferry-corridor-audit/nb-interior',
)

ATLAS_PX = 4096
AO_BAKE_PX = 1024
JPEG_QUALITY = 88
SHARP_ANGLE = math.radians(38.0)
TAU = math.tau

# Warm amber LED display emissive factor for glTF viewers (load_emb keeps glow=False so daytime text stays crisp).
LED_AMBER_EMISSIVE = (1.0, 0.68, 0.22)

HERO_SOURCES = [
    dict(
        id='sf-ferry-building-great-seal-1898',
        value='1898 San Francisco Ferry Building 2F Grand Nave circular State of California Great Seal Venetian marble terrazzo mosaic medallion (~18 ft / 5.55 m diameter, subtle beveled cast-bronze ring)',
        url='https://www.ferrybuildingmarketplace.com/history/',
        usedFor='ferryGreatSeal-v1.glb 5.55 m diameter, 1.4 cm bevelled bronze rim and 4K honed marble tesserae PBR medallion',
    ),
    dict(
        id='sf-ferry-building-marketplace-stalls',
        value='San Francisco Ferry Building Marketplace 1F open-nave artisan stall alcoves (~3.8 m modular stall bay, <= 1.35 m alcove counter depth, 2.65 m transom height, walnut/Carrara counters, espresso machines, pastry vitrines, flower/cheese/wine displays, enamel blade signs, emerald/cream subway tile, perforated steel folding gates)',
        url='https://www.ferrybuildingmarketplace.com/merchants/',
        usedFor='ferryMarketStall-v1.glb 3.80 m x 1.35 m x 2.65 m artisan marketplace stall hero asset',
    ),
    dict(
        id='sf-ferry-building-departures-sign',
        value='San Francisco Ferry Building Central Crossing overhead double-sided dark-bronze amber-LED ferry departure schedule board (4.80 m wide x 0.24 m deep x 1.25 m tall suspended to 4.90 m 1F ceiling)',
        url='https://sanfranciscobayferry.com/downtown-san-francisco-ferry-terminal',
        usedFor='ferryDeparturesSign-v1.glb 4.80 m x 0.24 m x 1.25 m double-sided hanging amber-LED departures sign',
    ),
    dict(
        id='sf-ferry-plaza-east-pier-patio',
        value='San Francisco Ferry Plaza bayfront East Pier waterfront dining pergola bays (5.20 m x 3.20 m x 2.75 m weathered cedar pergola, navy/cream striped Sunbrella umbrellas, bistro tables & chairs, stainless patio heater, Port of SF coastal aluminum wayfinding sign)',
        url='https://sfport.com/ferry-building',
        usedFor='ferryBayPatio-v1.glb 5.20 m x 3.20 m x 2.75 m bayfront waterfront dining pergola patio',
    ),
    dict(
        id='sf-ferry-building-1898-plaque',
        value='San Francisco Ferry Building 1898 historic cast-bronze architectural dedication plaque (Architect A. Page Brown, Est. 1898, Port of San Francisco) framed in carved Colusa sandstone plinth surround (1.15 m x 0.10 m x 0.85 m)',
        url='https://www.ferrybuildingmarketplace.com/history/',
        usedFor='ferryBronzePlaque-v1.glb 1.15 m x 0.10 m x 0.85 m cast-bronze plaque & sandstone plinth',
    ),
    dict(
        id='sf-ferry-building-gourmet-counters',
        value='San Francisco Ferry Building Marketplace 1F honey-oak slatted & Carrara marble gourmet bakery and espresso alcoves (3.70 m W x 1.40 m D x 2.85 m H; pastry & cheese display showcase, commercial dual-group stainless espresso bar, glazed white subway tile & framed slate chalkboard, honey-oak gourmet pantry shelving)',
        url='https://www.ferrybuildingmarketplace.com/merchants/',
        usedFor='ferryGourmetCounter-v1.glb 3.70 m x 1.40 m x 2.85 m honey-oak & marble bakery/espresso hero counter',
    ),
    dict(
        id='sf-ferry-building-bistro-sets',
        value='San Francisco Ferry Building Marketplace 1F interior Parisian café seating clusters beside open alcove flanks (1.55 m W x 1.32 m D x 1.10 m H; veined Carrara marble brass-rimmed café table, woven French rattan bistro chairs, floral vase & espresso cups, standing walnut A-frame menu chalkboard)',
        url='https://www.ferrybuildingmarketplace.com/merchants/',
        usedFor='ferryBistroSet-v1.glb 1.55 m x 1.32 m x 1.10 m Parisian bistro seating & A-frame chalkboard hero set',
    ),
]

# Semantic material definitions per hero GLB.
# `is_metal` controls glTF metallicFactor (1.0 when ORM-driven bare metal/iron, 0.0 on dielectrics).
SEMANTIC_MATS = {
    'ferryGreatSeal': [
        dict(name='seal_marble_mosaic:stone', shaderTag='stone', surfaceClass='stone-concrete',
             surfaceTagId=9, is_metal=False),
        dict(name='seal_bronze_rim:bronze', shaderTag='bronze', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
    ],
    'ferryMarketStall': [
        dict(name='stall_walnut_oak:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, is_metal=False),
        dict(name='stall_marble_tile:stone', shaderTag='stone', surfaceClass='stone-concrete',
             surfaceTagId=9, is_metal=False),
        dict(name='stall_brass_chrome:metal', shaderTag='metal', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='stall_blade_enamel:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, is_metal=False),
        dict(name='stall_lattice_gate:iron', shaderTag='iron', surfaceClass='cast-iron',
             surfaceTagId=3, is_metal=True),
        dict(name='stall_vitrine_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, is_metal=False),
        dict(name='stall_artisan_goods:fabric', shaderTag='fabric', surfaceClass='fabric',
             surfaceTagId=5, is_metal=False),
    ],
    'ferryDeparturesSign': [
        dict(name='departures_bronze_frame:bronze', shaderTag='bronze', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='departures_hanger_steel:iron', shaderTag='iron', surfaceClass='cast-iron',
             surfaceTagId=3, is_metal=True),
        dict(name='departures_led_glass:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, is_metal=False, emissive=LED_AMBER_EMISSIVE),
    ],
    'ferryBayPatio': [
        dict(name='bay_patio_cedar:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, is_metal=False),
        dict(name='bay_patio_umbrella_canvas:fabric', shaderTag='fabric', surfaceClass='fabric',
             surfaceTagId=5, is_metal=False),
        dict(name='bay_patio_bistro_metal:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, is_metal=False),
        dict(name='bay_patio_heater_stainless:metal', shaderTag='metal', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='bay_patio_iron_hardware:iron', shaderTag='iron', surfaceClass='cast-iron',
             surfaceTagId=3, is_metal=True),
    ],
    'ferryBronzePlaque': [
        dict(name='plaque_cast_bronze:bronze', shaderTag='bronze', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='plaque_sandstone_plinth:stone', shaderTag='stone', surfaceClass='stone-concrete',
             surfaceTagId=9, is_metal=False),
    ],
    'ferryGourmetCounter': [
        dict(name='gourmet_honey_oak:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, is_metal=False),
        dict(name='gourmet_marble_tile:stone', shaderTag='stone', surfaceClass='stone-concrete',
             surfaceTagId=9, is_metal=False),
        dict(name='gourmet_stainless_brass:metal', shaderTag='metal', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='gourmet_bronze_canopy:bronze', shaderTag='bronze', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='gourmet_chalkboard_slate:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, is_metal=False),
        dict(name='gourmet_vitrine_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, is_metal=False, alpha_blend=0.24),
        dict(name='gourmet_artisan_pastry:fabric', shaderTag='fabric', surfaceClass='fabric',
             surfaceTagId=5, is_metal=False),
    ],
    'ferryBistroSet': [
        dict(name='bistro_carrara_marble:stone', shaderTag='stone', surfaceClass='stone-concrete',
             surfaceTagId=9, is_metal=False),
        dict(name='bistro_rattan_weave:fabric', shaderTag='fabric', surfaceClass='fabric',
             surfaceTagId=5, is_metal=False),
        dict(name='bistro_honey_oak:wood', shaderTag='wood', surfaceClass='wood',
             surfaceTagId=6, is_metal=False),
        dict(name='bistro_chalkboard_slate:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, is_metal=False),
        dict(name='bistro_brass_rim:metal', shaderTag='metal', surfaceClass='bare-metal',
             surfaceTagId=2, is_metal=True),
        dict(name='bistro_cast_iron_base:iron', shaderTag='iron', surfaceClass='cast-iron',
             surfaceTagId=3, is_metal=True),
        dict(name='bistro_vase_glass:clear-glass', shaderTag='clear-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, is_metal=False, alpha_blend=0.24),
        dict(name='bistro_floral_bouquet:foliage', shaderTag='foliage', surfaceClass='foliage',
             surfaceTagId=7, is_metal=False),
    ],
}

MATERIAL_DESCRIPTIONS = {
    'seal_marble_mosaic:stone': '1898 Venetian marble terrazzo mosaic medallion depicting the State of California Great Seal with honed stone tesserae & mortar relief',
    'seal_bronze_rim:bronze': 'subtle beveled cast-bronze architectural rim ring framing the 5.55 m Great Seal mosaic medallion',
    'stall_walnut_oak:wood': 'oiled American walnut counter cabinetry, overhead fascia trim, honey-oak wine/cheese shelving, chalkboard frames & wicker baskets',
    'stall_marble_tile:stone': 'veined Carrara marble counter slab and crackle-glazed emerald & cream subway tile backsplash',
    'stall_brass_chrome:metal': 'brushed chrome 2-group commercial espresso machine, brushed brass tile trim bar, counter footrail & pastry vitrine mullions',
    'stall_blade_enamel:painted-metal': 'double-sided navy enamel & aged bronze merchant blade signs and matte slate menu chalkboards',
    'stall_lattice_gate:iron': 'weathered dark gunmetal-bronze riveted wrought-steel perforated folding marketplace lattice gate wings',
    'stall_vitrine_glass:clear-glass': 'tempered architectural pastry vitrine glazing panels and dark bottle glass accents',
    'stall_artisan_goods:fabric': 'linen-lined sourdough bread & croissant baskets and lush California dahlia, sunflower & hydrangea market bouquets',
    'departures_bronze_frame:bronze': 'beveled dark-bronze overhead signage cabinet with raised brushed-brass FERRY DEPARTURES header lettering & corner rivets',
    'departures_hanger_steel:iron': 'gunmetal-steel vertical ceiling suspension rods, clevis shackles and soffit escutcheon flanges',
    'departures_led_glass:emissive-glass': 'double-sided recessed matte anti-glare dark-glass warm amber-LED departure schedule display matrix',
    'bay_patio_cedar:wood': 'weathered coastal cedar waterfront dining pergola posts, knee braces, sculpted beams, rafters & wood umbrella pole',
    'bay_patio_umbrella_canvas:fabric': 'navy-blue and cream striped woven Sunbrella canvas octagonal market umbrella & pergola header valance',
    'bay_patio_bistro_metal:painted-metal': 'dark coastal charcoal-green powder-coated Parisian bistro tables/chairs and coastal-weathered aluminum FERRY PLAZA wayfinding sign',
    'bay_patio_heater_stainless:metal': 'tall brushed-stainless commercial mushroom waterfront patio heater & spun parabolic reflector hood',
    'bay_patio_iron_hardware:iron': 'bolted dark gunmetal cast-iron pergola post shoes, tie brackets, umbrella weighted base & coastal sign post',
    'plaque_cast_bronze:bronze': 'aged 1898 cast-bronze historic landmark dedication plaque with raised brass lettering, beaded border & verdigris crevices',
    'plaque_sandstone_plinth:stone': 'carved Beaux-Arts Colusa sandstone rosette coffer, dentil frieze and stepped architectural plinth surround',
    'gourmet_honey_oak:wood': 'tightly spaced vertical golden honey-oak counter slats, oak chalkboard frame, gourmet back pantry shelving & espresso portafilter handles',
    'gourmet_marble_tile:stone': 'veined Carrara marble countertop slab, white glazed ceramic subway tile back wall & porcelain espresso cups',
    'gourmet_stainless_brass:metal': 'brushed stainless-steel commercial dual-group espresso machine, gleaming brass customer footrail, showcase mullions & soffit spotlight bezels',
    'gourmet_bronze_canopy:bronze': 'dark-bronze architectural canopy header rail, alcove framing pilasters, recessed toe-kick & coffee grinder base',
    'gourmet_chalkboard_slate:painted-metal': 'oak-framed matte black slate BAY BAKERY & ESPRESSO menu chalkboard',
    'gourmet_vitrine_glass:clear-glass': 'crystal-clear low-iron tempered pastry showcase glazing canopy, sneeze shield, side cheeks & glossy olive oil bottles',
    'gourmet_artisan_pastry:fabric': 'tiered artisan bakery croissants, sourdough boules, fruit tarts, cheese wheels & woven gourmet pantry baskets',
    'bistro_carrara_marble:stone': 'veined white Carrara marble square cafe tabletop & glazed porcelain espresso cups and saucers',
    'bistro_rattan_weave:fabric': 'black-and-white woven Parisian French rattan bistro chair seats and curved backrests',
    'bistro_honey_oak:wood': 'sculpted steam-bent golden honey-oak bistro chair frames & standing walnut/oak A-frame menu chalkboard rails',
    'bistro_chalkboard_slate:painted-metal': 'double-sided matte black slate FERRY BUILDING MARKETPLACE A-frame menu chalkboard panels',
    'bistro_brass_rim:metal': 'gleaming brushed-brass cafe tabletop perimeter band & A-frame top folding hinges',
    'bistro_cast_iron_base:iron': 'matte sand-cast iron Parisian cafe table pedestal column, curved scroll feet & A-frame spreader stays',
    'bistro_vase_glass:clear-glass': 'clear low-iron glass tabletop flower vase with glossy specular water-line shimmer',
    'bistro_floral_bouquet:foliage': 'sunlit yellow daisy blooms & coastal olive foliage tabletop centerpiece bouquet',
}


# ============================================================================ color & image DSP (pure NumPy + Blender)

def srgb_decode(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.04045, x / np.float32(12.92), np.power((x + np.float32(0.055)) / np.float32(1.055), np.float32(2.4))).astype(np.float32)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.0031308, x * np.float32(12.92), np.float32(1.055) * np.power(x, np.float32(1.0 / 2.4)) - np.float32(0.055)).astype(np.float32)


def lin_hex(hexstr):
    h = hexstr.lstrip('#')
    c = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    return srgb_decode(c)


def load_master_srgb(path):
    """Load JPEG via Blender into float32 (H, W, 3) sRGB array, row 0 = bottom (matches Blender UV v=0)."""
    assert os.path.isfile(path), f'missing Nano Banana PBR master: {path}'
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[:, :, :3].copy()


def _lanczos_weights(src_n, dst_n, a=3):
    scale = src_n / float(dst_n)
    support = a * max(1.0, scale)
    centers = (np.arange(dst_n, dtype=np.float64) + 0.5) * scale - 0.5
    left = np.floor(centers - support).astype(np.int64)
    ksize = int(math.ceil(2.0 * support)) + 2
    offs = np.arange(ksize, dtype=np.int64)[None, :]
    idx = left[:, None] + offs
    dist = (idx - centers[:, None]) / max(1.0, scale)
    w = np.where(np.abs(dist) < a, np.sinc(dist) * np.sinc(dist / a), 0.0)
    w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    w = (w / w_sum).astype(np.float32)
    idx = np.clip(idx, 0, src_n - 1)
    return idx, w


def lanczos3_resize(img, dst_h, dst_w):
    """Exact separable Lanczos-3 resample of (H, W, C) float32 image."""
    src_h, src_w = img.shape[:2]
    if src_h == dst_h and src_w == dst_w:
        return img.copy()
    is_2d = img.ndim == 2
    arr = img[:, :, None] if is_2d else img
    c = arr.shape[2]

    # Horizontal pass (process in chunks of rows to stay memory-lean at 4K)
    ix, wx = _lanczos_weights(src_w, dst_w, a=3)
    tmp = np.empty((src_h, dst_w, c), dtype=np.float32)
    for r0 in range(0, src_h, 256):
        r1 = min(src_h, r0 + 256)
        # arr[r0:r1, ix, :] -> (rows, dst_w, k, c)
        tmp[r0:r1] = np.einsum('rwkc,wk->rwc', arr[r0:r1, ix, :], wx, optimize=True)

    # Vertical pass
    iy, wy = _lanczos_weights(src_h, dst_h, a=3)
    out = np.empty((dst_h, dst_w, c), dtype=np.float32)
    for c0 in range(0, dst_w, 256):
        c1 = min(dst_w, c0 + 256)
        out[:, c0:c1] = np.einsum('hkrc,hk->hrc', tmp[iy, c0:c1, :], wy, optimize=True)

    del tmp
    np.clip(out, 0.0, 1.0, out=out)
    return out[:, :, 0] if is_2d else out


def box_blur_3x3(a):
    p = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2), mode='edge')
    return (
        p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
        + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * np.float32(1.0 / 16.0)


def unsharp_srgb(img, amount=0.45, passes=2):
    blur = img
    for _ in range(passes):
        blur = box_blur_3x3(blur)
    return np.clip(img + (img - blur) * np.float32(amount), 0.0, 1.0)


def luma_rgb(rgb):
    return (rgb[:, :, 0] * np.float32(0.2126)
            + rgb[:, :, 1] * np.float32(0.7152)
            + rgb[:, :, 2] * np.float32(0.0722))


def hash_noise_2d(h, w, scale_y, scale_x, seed):
    """Smooth tileable-friendly bilinear 2D value noise in [0, 1] float32."""
    rng = np.random.default_rng(seed)
    gh = max(4, int(scale_y))
    gw = max(4, int(scale_x))
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.linspace(0.0, gh - 1.0001, h, dtype=np.float32)
    xs = np.linspace(0.0, gw - 1.0001, w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    fy = fy * fy * (np.float32(3.0) - np.float32(2.0) * fy)
    fx = fx * fx * (np.float32(3.0) - np.float32(2.0) * fx)
    top = grid[y0[:, None], x0[None, :]] * (np.float32(1.0) - fx) + grid[y0[:, None], x1[None, :]] * fx
    bot = grid[y1[:, None], x0[None, :]] * (np.float32(1.0) - fx) + grid[y1[:, None], x1[None, :]] * fx
    return (top * (np.float32(1.0) - fy) + bot * fy).astype(np.float32)


def fbm_2d(h, w, base_freq, seed, octaves=3):
    tot = np.zeros((h, w), dtype=np.float32)
    amp, norm = np.float32(1.0), np.float32(0.0)
    for o in range(octaves):
        f = base_freq * (2 ** o)
        tot += hash_noise_2d(h, w, f, f, seed + o * 997) * amp
        norm += amp
        amp *= np.float32(0.5)
    return tot / norm


def scharr_normal(height, strength=1.0):
    """Multi-scale Scharr derivative -> OpenGL +Y tangent-space normal map in [0, 1]."""
    p = np.pad(height, ((1, 1), (1, 1)), mode='edge')
    # 3x3 Scharr kernel (exact rotational symmetry)
    du = (
        np.float32(3.0) * (p[:-2, 2:] - p[:-2, :-2])
        + np.float32(10.0) * (p[1:-1, 2:] - p[1:-1, :-2])
        + np.float32(3.0) * (p[2:, 2:] - p[2:, :-2])
    ) * np.float32(1.0 / 32.0)
    dv = (
        np.float32(3.0) * (p[2:, :-2] - p[:-2, :-2])
        + np.float32(10.0) * (p[2:, 1:-1] - p[:-2, 1:-1])
        + np.float32(3.0) * (p[2:, 2:] - p[:-2, 2:])
    ) * np.float32(1.0 / 32.0)
    del p

    # Add a softer 2x-blurred medium-frequency derivative so bevels & masonry grooves read at mid-range
    h2 = box_blur_3x3(box_blur_3x3(height))
    p2 = np.pad(h2, ((2, 2), (2, 2)), mode='edge')
    du2 = (p2[2:-2, 4:] - p2[2:-2, :-4]) * np.float32(0.25)
    dv2 = (p2[4:, 2:-2] - p2[:-4, 2:-2]) * np.float32(0.25)
    del h2, p2

    gx = (du + du2 * np.float32(0.65)) * np.float32(strength)
    gy = (dv + dv2 * np.float32(0.65)) * np.float32(strength)
    del du, dv, du2, dv2

    nx = -gx
    ny = -gy
    inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + np.float32(1.0))
    nrm = np.empty((height.shape[0], height.shape[1], 3), dtype=np.float32)
    nrm[:, :, 0] = nx * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 1] = ny * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 2] = inv_len * np.float32(0.5) + np.float32(0.5)
    return nrm


def clamp_dielectric_linear(lin_rgb, lo=0.032, hi=0.84):
    """Enforce natural physical dielectric linear reflectance bounds (0.03-0.85)."""
    return np.clip(lin_rgb, np.float32(lo), np.float32(hi))


def crop_quad(img, u0, v0, u1, v1):
    """Crop normalized Blender-space region [u0..u1, v0..v1] (v=0 bottom, v=1 top)."""
    H, W = img.shape[:2]
    x0, x1 = int(round(u0 * W)), int(round(u1 * W))
    y0, y1 = int(round(v0 * H)), int(round(v1 * H))
    return img[y0:y1, x0:x1].copy()


def paste_region(dst, src, u0, v0, u1, v1):
    """Paste src into normalized region [u0..u1, v0..v1] of dst (resizing if off by 1 px)."""
    H, W = dst.shape[:2]
    x0, x1 = int(round(u0 * W)), int(round(u1 * W))
    y0, y1 = int(round(v0 * H)), int(round(v1 * H))
    th, tw = y1 - y0, x1 - x0
    if src.shape[0] != th or src.shape[1] != tw:
        src = lanczos3_resize(src, th, tw)
    dst[y0:y1, x0:x1] = src


def ss_np(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


# ============================================================================ Procedural 4K Sub-Texture Synthesizers

def synth_walnut_tile(h, w, seed=101):
    """4K dark oiled American walnut timber plank texture (linear albedo, rough, metal, ao, height)."""
    gy = hash_noise_2d(h, w, 6, 42, seed)
    gfine = hash_noise_2d(h, w, 24, 320, seed + 7)
    pores = hash_noise_2d(h, w, 64, 640, seed + 19)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ring = np.sin((xs * np.float32(34.0) + gy * np.float32(1.4) + ys * np.float32(0.5)) * np.float32(math.pi)) * np.float32(0.5) + np.float32(0.5)
    grain = ring * np.float32(0.50) + gfine * np.float32(0.38) + pores * np.float32(0.12)
    dark_w = lin_hex('#362114')
    warm_w = lin_hex('#5c3a22')
    alb = dark_w[None, None, :] + (warm_w - dark_w)[None, None, :] * grain[:, :, None]
    seam = np.abs(np.mod(xs * np.float32(5.0) + np.float32(0.5), np.float32(1.0)) - np.float32(0.5))
    groove = np.float32(1.0) - ss_np(0.006, 0.018, seam)
    alb *= (np.float32(1.0) - groove[:, :, None] * np.float32(0.35))
    alb = clamp_dielectric_linear(alb)
    rough = np.clip(np.float32(0.38) + (np.float32(1.0) - grain) * np.float32(0.12) + groove * np.float32(0.28), 0.34, 0.76)
    metal = np.zeros((h, w), dtype=np.float32)
    ao = np.clip(np.float32(0.90) + np.float32(0.10) * grain - groove * np.float32(0.30), 0.45, 1.0)
    height = grain * np.float32(0.14) - groove * np.float32(0.35) - (np.float32(1.0) - pores) * np.float32(0.06)
    return alb, rough, metal, ao, height


def synth_carrara_marble_tile(h, w, seed=202):
    """4K honed veined Italian Carrara marble slab."""
    n1 = fbm_2d(h, w, 10, seed, 3)
    n2 = fbm_2d(h, w, 28, seed + 13, 3)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    wave = np.abs(np.sin((xs * np.float32(3.8) + ys * np.float32(2.4) + n1 * np.float32(2.6) + n2 * np.float32(0.9)) * np.float32(math.pi)))
    vein = np.power(np.float32(1.0) - wave, np.float32(5.5))
    vein2 = np.power(np.float32(1.0) - np.abs(np.sin((xs * np.float32(7.5) - ys * np.float32(5.0) + n2 * np.float32(3.1)) * np.float32(math.pi))), np.float32(8.0)) * np.float32(0.55)
    v_tot = np.clip(vein + vein2, 0.0, 1.0)
    base_m = lin_hex('#dbd8d2')
    vein_m = lin_hex('#8a8c90')
    alb = base_m[None, None, :] * (np.float32(0.95) + np.float32(0.08) * n1[:, :, None])
    alb = alb + (vein_m[None, None, :] - alb) * (v_tot[:, :, None] * np.float32(0.70))
    alb = clamp_dielectric_linear(alb, lo=0.05, hi=0.80)
    rough = np.clip(np.float32(0.22) + v_tot * np.float32(0.08) + (n2 - np.float32(0.5)) * np.float32(0.04), 0.18, 0.34)
    metal = np.zeros((h, w), dtype=np.float32)
    ao = np.clip(np.float32(0.96) - v_tot * np.float32(0.06), 0.85, 1.0)
    height = (np.float32(0.5) - v_tot) * np.float32(0.06) + (n2 - np.float32(0.5)) * np.float32(0.03)
    return alb, rough, metal, ao, height


def synth_brushed_metal_tile(h, w, base_hex='#cfd4d8', rough_mid=0.25, metal_val=0.90, seed=303):
    """4K horizontally brushed stainless steel / chrome / architectural brass / bronze."""
    brush = hash_noise_2d(h, w, 256, 24, seed)
    fine = hash_noise_2d(h, w, 512, 48, seed + 17)
    var = fbm_2d(h, w, 12, seed + 31, 2)
    b = brush * np.float32(0.65) + fine * np.float32(0.35)
    col = lin_hex(base_hex)
    alb = np.clip(col[None, None, :] * (np.float32(0.88) + np.float32(0.22) * b[:, :, None]) * (np.float32(0.94) + np.float32(0.12) * var[:, :, None]), 0.04, 0.90)
    rough = np.clip(np.float32(rough_mid) + (np.float32(0.5) - b) * np.float32(0.10) + (var - np.float32(0.5)) * np.float32(0.06), 0.16, 0.46)
    metal = np.clip(np.full((h, w), metal_val, dtype=np.float32) - (np.float32(1.0) - var) * np.float32(0.06), 0.72, 0.95)
    ao = np.clip(np.float32(0.92) + np.float32(0.08) * b, 0.80, 1.0)
    height = (b - np.float32(0.5)) * np.float32(0.10)
    return alb, rough, metal, ao, height


def synth_dark_iron_tile(h, w, base_hex='#2f3335', rough_mid=0.45, metal_val=0.80, seed=404):
    """4K weathered sand-cast gunmetal / wrought-iron architectural steel."""
    pebble = hash_noise_2d(h, w, 320, 320, seed)
    mottle = fbm_2d(h, w, 16, seed + 11, 3)
    col = lin_hex(base_hex)
    rust = lin_hex('#5e3820')
    rust_m = ss_np(0.72, 0.90, mottle) * np.float32(0.28)
    alb = col[None, None, :] * (np.float32(0.84) + np.float32(0.32) * mottle[:, :, None]) * (np.float32(0.92) + np.float32(0.16) * pebble[:, :, None])
    alb = alb + (rust[None, None, :] - alb) * rust_m[:, :, None]
    alb = np.clip(alb, 0.03, 0.65)
    rough = np.clip(np.float32(rough_mid) + (pebble - np.float32(0.5)) * np.float32(0.12) + rust_m * np.float32(0.35), 0.28, 0.82)
    metal = np.clip(np.float32(metal_val) * (np.float32(1.0) - rust_m * np.float32(0.85)), 0.15, 0.88)
    ao = np.clip(np.float32(0.86) + np.float32(0.14) * pebble, 0.70, 1.0)
    height = (pebble - np.float32(0.5)) * np.float32(0.16) + rust_m * np.float32(0.12)
    return alb, rough, metal, ao, height


def synth_bistro_enamel_tile(h, w, base_hex='#2f3c33', rough_mid=0.44, seed=505):
    """4K satin coastal powder-coated Parisian bistro metal (dielectric paint layer)."""
    mottle = fbm_2d(h, w, 18, seed, 3)
    fine = hash_noise_2d(h, w, 256, 256, seed + 23)
    col = lin_hex(base_hex)
    alb = clamp_dielectric_linear(col[None, None, :] * (np.float32(0.90) + np.float32(0.20) * mottle[:, :, None]) * (np.float32(0.96) + np.float32(0.08) * fine[:, :, None]))
    rough = np.clip(np.float32(rough_mid) + (mottle - np.float32(0.5)) * np.float32(0.12), 0.34, 0.58)
    metal = np.zeros((h, w), dtype=np.float32)
    ao = np.clip(np.float32(0.92) + np.float32(0.08) * fine, 0.80, 1.0)
    height = (fine - np.float32(0.5)) * np.float32(0.05)
    return alb, rough, metal, ao, height


def synth_clear_glass_tile(h, w):
    """4K low-iron reflective vitrine glass (top half) + deep emerald Bordeaux wine bottle glass (bottom half)."""
    alb = np.zeros((h, w, 3), dtype=np.float32)
    mid = h // 2
    # Bottom half: deep glossy Bordeaux wine-bottle green glass
    alb[:mid] = lin_hex('#1a2b1c')
    # Top half: subtle smoked architectural display glazing (reads glossy & sleek, never chalky white!)
    alb[mid:] = lin_hex('#2f3f44')
    rough = np.full((h, w), 0.07, dtype=np.float32)
    metal = np.zeros((h, w), dtype=np.float32)
    ao = np.ones((h, w), dtype=np.float32)
    height = np.zeros((h, w), dtype=np.float32)
    return alb, rough, metal, ao, height


# ============================================================================ 4K Nano Banana Atlas Compositors

def build_atlas_great_seal(masters):
    """Full 4096x4096 PBR atlas for ferryGreatSeal-v1.glb."""
    H = W = ATLAS_PX
    src = masters['seal']
    up = unsharp_srgb(lanczos3_resize(src, H, W), amount=0.55, passes=2)

    # Boost Venetian marble mosaic saturation (+24%) and deepen gamma/contrast (gamma=1.18)
    # so terracotta, emerald laurel, antique gold, and navy tesserae retain unmistakable richness
    # at oblique 2F Great Nave viewing angles under the bright skylight (matching real vlog #44).
    lum_pre = luma_rgb(up)[:, :, None]
    up_sat = np.clip(lum_pre + (up - lum_pre) * np.float32(1.24), np.float32(0.0), np.float32(1.0))
    up_rich = np.power(np.clip(up_sat, np.float32(1e-4), np.float32(1.0)), np.float32(1.18))
    lin = clamp_dielectric_linear(srgb_decode(up_rich), lo=0.032, hi=0.78)
    lum = luma_rgb(up_rich)

    # Tesserae micro-grout detection: local high-pass negative peaks correspond to mortar lines
    blur = box_blur_3x3(box_blur_3x3(box_blur_3x3(lum)))
    local_diff = lum - blur
    grout = ss_np(-0.015, -0.14, local_diff)
    fine_stone = hash_noise_2d(H, W, 512, 512, 1101)
    med_stone = fbm_2d(H, W, 32, 1102, 3)

    # Subtle stone micro-grain on marble tesserae (razor sharp at 4K)
    lin *= (np.float32(0.95) + np.float32(0.10) * fine_stone[:, :, None])
    lin = clamp_dielectric_linear(lin, lo=0.032, hi=0.78)

    # Honed matte-satin Venetian marble terrazzo: 0.56-0.68 on tesserae, 0.78-0.88 in mortar grout.
    # Suppresses grazing-angle Fresnel skylight mirror washout on the 2F mezzanine floor while
    # keeping subtle stone micro-sheen; marble tesserae remain strictly dielectric (metal=0.0).
    rough = np.clip(
        np.float32(0.62)
        + (med_stone - np.float32(0.5)) * np.float32(0.10)
        + (fine_stone - np.float32(0.5)) * np.float32(0.04)
        + grout * np.float32(0.22),
        0.56, 0.88,
    )
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.clip(np.float32(0.96) - grout * np.float32(0.36) - (np.float32(1.0) - fine_stone) * np.float32(0.04), 0.45, 1.0)
    height = (local_diff * np.float32(1.1) - grout * np.float32(0.26) + (fine_stone - np.float32(0.5)) * np.float32(0.06))

    # Fill outer corner zone (r > 0.468) with rich aged brushed architectural bronze for the 3D beveled rim!
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.hypot((xx + 0.5) / W - 0.5, (yy + 0.5) / H - 0.5)
    is_bronze = rr > np.float32(0.468)
    if is_bronze.any():
        b_alb, b_r, b_m, b_ao, b_h = synth_brushed_metal_tile(H, W, base_hex='#7d623e', rough_mid=0.30, metal_val=1.0, seed=1109)
        lin[is_bronze] = b_alb[is_bronze]
        rough[is_bronze] = b_r[is_bronze]
        metal[is_bronze] = np.float32(1.0)
        ao[is_bronze] = b_ao[is_bronze]
        height[is_bronze] = b_h[is_bronze]

    nrm = scharr_normal(height, strength=4.2)
    return lin, rough, metal, ao, nrm


def _compose_departures_6row_led(bl_src):
    """Compose 6 unique SF Bay Ferry amber dot-matrix LED schedule rows from the 5-row BL signage plate.
    Bottom-to-top row order (58 px per row -> 348 px tall x 512 px wide):
      Row 5 (Left-Top):    SAUSALITO  12:15
      Row 4 (Left-Mid):    VALLEJO    12:30
      Row 3 (Left-Bot):    OAKLAND    12:40
      Row 2 (Right-Top):   TIBURON    12:45  (exact dot-matrix glyphs sampled from same master plate!)
      Row 1 (Right-Mid):   ALAMEDA    12:50
      Row 0 (Right-Bot):   LARKSPUR   13:00
    """
    rh = 58
    bw = bl_src.shape[1]
    # Exact 58 px row slices in bottom-to-top 512x512 BL quadrant:
    # Row 0 LARKSPUR [35..93], Row 1 ALAMEDA [93..151], Row 2 OAKLAND [151..209],
    # Row 3 VALLEJO [209..267], Row 4 SAUSALITO [267..325].
    r_lark = bl_src[35:35 + rh].copy()
    r_alam = bl_src[93:93 + rh].copy()
    r_oak  = bl_src[151:151 + rh].copy()
    r_vall = bl_src[209:209 + rh].copy()
    r_saus = bl_src[267:267 + rh].copy()

    # Build clean dark-glass LED row template (preserving exact horizontal divider seams & side bezel)
    r_tibu = r_oak.copy()
    blank = r_oak[:, 262:332, :]  # clean empty dark LED panel between destination & departure time
    bw_tile = blank.shape[1]
    for x0 in range(38, 336, bw_tile):
        x1 = min(x0 + bw_tile, 336)
        r_tibu[:, x0:x1, :] = blank[:, :x1 - x0, :]

    # Extract exact 35 px tall x 24 px wide dot-matrix glyphs (y=11..46 inside each 58 px row)
    # and paste at exact monospaced 26.5 px character column pitch!
    def grab(row_img, x_start, width=24):
        return row_img[10:47, x_start:x_start + width, :]

    g_T = grab(r_saus, 231, 24)      # SAUSALI[T]O
    g_I = grab(r_saus, 205, 24)      # SAUSAL[I]TO
    g_P = grab(r_lark, 178, 24)      # LARKS[P]UR -> symmetric vertical union yields pixel-identical 'B'!
    g_B = np.maximum(g_P, g_P[::-1, :, :])
    g_U = grab(r_saus, 98, 24)       # SA[U]SALITO
    g_R = grab(r_lark, 98, 24)       # LA[R]KSPUR
    g_O = grab(r_oak, 45, 24)        # [O]AKLAND
    g_N = grab(r_oak, 178, 24)       # OAKLA[N]D

    col_xs = [45, 71, 98, 125, 151, 178, 205]
    for cx, glyph in zip(col_xs, [g_T, g_I, g_B, g_U, g_R, g_O, g_N]):
        r_tibu[10:47, cx:cx + glyph.shape[1], :] = glyph

    # Departure time `12:45`: keep `12:4` from OAKLAND 12:40 (`x=336..442`) and paste `5` from SAUSALITO 12:15 (`x=442..469`)
    r_tibu[10:47, 442:469, :] = r_saus[10:47, 442:469, :]

    # Stack 6 unique rows bottom-to-top: LARKSPUR, ALAMEDA, TIBURON, OAKLAND, VALLEJO, SAUSALITO
    return np.concatenate([r_lark, r_alam, r_tibu, r_oak, r_vall, r_saus], axis=0)


def build_atlas_departures_sign(masters):
    """Full 4096x4096 PBR atlas for ferryDeparturesSign-v1.glb.
    Layout (Blender UV v=0 bottom, v=1 top):
      - [0.00..1.00, 0.72..1.00] (4096 x 1147): Header `FERRY DEPARTURES - GATES B C E F G`
      - [0.00..1.00, 0.43..0.72] (4096 x 1188): Left 3 LED rows (`SAUSALITO 12:15`, `VALLEJO 12:30`, `OAKLAND 12:40`)
      - [0.00..1.00, 0.14..0.43] (4096 x 1188): Right 3 LED rows (`TIBURON 12:45`, `ALAMEDA 12:50`, `LARKSPUR 13:00`)
      - [0.00..0.50, 0.00..0.14]: Brushed dark architectural bronze cabinet metal
      - [0.50..1.00, 0.00..0.14]: Gunmetal steel suspension rods & brackets
    """
    H = W = ATLAS_PX
    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.36, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    # Crop BL quadrant of signage atlas (u in [0.0, 0.5], v in [0.0, 0.5]) -> 512 x 512 bottom-to-top
    bl_src = crop_quad(masters['signage'], 0.0, 0.0, 0.5, 0.5)
    y_bot = int(round(0.14 * H))        # 573 px: bottom bronze/steel material strip
    y_hdr = int(round(0.72 * H))        # 2949 px: split between 6-row LED panel and bronze header plaque
    led_h = y_hdr - y_bot               # 2376 px (6 rows x 396 px each!)
    hdr_h = H - y_hdr                   # 1147 px

    # 1. Upper crisp high-contrast `FERRY DEPARTURES` + crimson digital clock `1:29` header (`emissive-glass`,
    #    matte rough `0.62`, metallic `0.0` so ceiling beam shadows NEVER darken or hide the title!).
    hdr_src = bl_src[336:512, :, :]
    hdr_up = unsharp_srgb(lanczos3_resize(hdr_src, hdr_h, W), amount=0.65, passes=2)
    hdr_lum = luma_rgb(hdr_up)
    hdr_txt = ss_np(0.24, 0.56, hdr_lum)
    # Deep matte dark-slate header backing + crisp bright warm-amber/gold `FERRY DEPARTURES` lettering
    dark_hdr = np.array([0.028, 0.026, 0.025], dtype=np.float32)
    gold_hdr = np.array([0.96, 0.78, 0.38], dtype=np.float32)
    hdr_lin = dark_hdr * (np.float32(1.0) - hdr_txt[:, :, None]) + gold_hdr * hdr_txt[:, :, None]
    # Crisp pure-numpy red LED clock `1:29` in the right corner (matching Real Vlog #11's red header clock!)
    _DIG57 = {
        '1': ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        '2': ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
        '9': ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
        ':': ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    }
    clk_x0 = W - 820
    clk_y0 = (hdr_h - 7 * 52) // 2
    hdr_lin[clk_y0 - 40:clk_y0 + 7 * 52 + 40, clk_x0 - 45:W - 110] = dark_hdr
    red_led = np.array([0.98, 0.09, 0.06], dtype=np.float32)
    for ci, ch in enumerate("1:29"):
        bmp = _DIG57[ch]
        for row_i, row_s in enumerate(bmp):
            for col_i, bit in enumerate(row_s):
                if bit == '1':
                    # Flip row_i because Blender UV v=0 is bottom, v=1 is top
                    yy0 = clk_y0 + (6 - row_i) * 52
                    xx0 = clk_x0 + ci * 168 + col_i * 28
                    hdr_lin[yy0 + 4:yy0 + 46, xx0 + 3:xx0 + 25] = red_led
    alb[y_hdr:] = np.clip(hdr_lin, 0.025, 0.98)
    rough[y_hdr:] = np.float32(0.62)
    metal[y_hdr:] = np.float32(0.0)
    ao[y_hdr:] = np.float32(1.0)
    height[y_hdr:] = hdr_txt * np.float32(0.08)

    # 2. Middle 6-row recessed dark-glass amber LED display (6 unique SF Bay Ferry routes!)
    led_6row = _compose_departures_6row_led(bl_src)
    led_up = unsharp_srgb(lanczos3_resize(led_6row, led_h, W), amount=0.55, passes=2)
    led_lin = srgb_decode(led_up)
    led_glow = ss_np(
        0.24, 0.60,
        led_up[:, :, 0] * np.float32(0.75) + led_up[:, :, 1] * np.float32(0.35) - led_up[:, :, 2] * np.float32(0.35),
    )
    yy_l = np.arange(led_h, dtype=np.float32)[:, None]
    xx_l = np.arange(W, dtype=np.float32)[None, :]
    dot_grid = (np.sin(xx_l * np.float32(math.pi / 4.0)) ** 2 * np.sin(yy_l * np.float32(math.pi / 4.0)) ** 2)
    dark_glass = np.clip(led_lin, np.float32(0.032), np.float32(0.95))
    amber_boost = dark_glass * (np.float32(1.0) + led_glow[:, :, None] * (np.float32(0.35) + np.float32(0.25) * dot_grid[:, :, None]))
    alb[y_bot:y_hdr] = np.clip(amber_boost, np.float32(0.032), np.float32(0.98))
    # Matte anti-glare etched optical display surface (`rough ~ 0.64`, `metallic = 0.0`) so overhead
    # Central Crossing skylight & crossing lamps NEVER create a white specular glare blob washing out
    # `OAKLAND 12:40` / `TIBURON 12:45` (`interior2` C5).
    rough[y_bot:y_hdr] = np.clip(np.float32(0.64) + (np.float32(1.0) - led_glow) * np.float32(0.04), 0.60, 0.70)
    metal[y_bot:y_hdr] = np.float32(0.0)
    ao[y_bot:y_hdr] = np.float32(1.0)
    height[y_bot:y_hdr] = led_glow * dot_grid * np.float32(0.06)

    # 3. Bottom strip: architectural dark bronze frame (left) + gunmetal hanger steel (right)
    b_alb, b_r, b_m, b_ao, b_h = synth_brushed_metal_tile(y_bot, W // 2, base_hex='#44382c', rough_mid=0.33, metal_val=0.84, seed=2203)
    alb[:y_bot, :W // 2] = b_alb
    rough[:y_bot, :W // 2] = b_r
    metal[:y_bot, :W // 2] = b_m
    ao[:y_bot, :W // 2] = b_ao
    height[:y_bot, :W // 2] = b_h

    s_alb, s_r, s_m, s_ao, s_h = synth_dark_iron_tile(y_bot, W - W // 2, base_hex='#2d3033', rough_mid=0.42, metal_val=0.80, seed=2207)
    alb[:y_bot, W // 2:] = s_alb
    rough[:y_bot, W // 2:] = s_r
    metal[:y_bot, W // 2:] = s_m
    ao[:y_bot, W // 2:] = s_ao
    height[:y_bot, W // 2:] = s_h

    nrm = scharr_normal(height, strength=3.8)
    return alb, rough, metal, ao, nrm


def build_atlas_bronze_plaque(masters):
    """Full 4096x4096 PBR atlas for ferryBronzePlaque-v1.glb.
    Layout (Blender UV):
      - TL [0.0..0.5, 0.5..1.0] (2048x2048): 1898 cast-bronze plaque w/ raised brass letters & verdigris
      - TR [0.5..1.0, 0.5..1.0] (2048x2048): Aged cast-bronze molding / bevel rim & corner studs
      - BL [0.0..0.5, 0.0..0.5] (2048x2048): Carved Beaux-Arts Colusa sandstone rosette & dentil frieze
      - BR [0.5..1.0, 0.0..0.5] (2048x2048): Dressed Colusa sandstone ashlar plinth sides & back
    """
    H = W = ATLAS_PX
    q = H // 2
    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.70, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    ext = masters['exterior']
    # TL: 1898 cast-bronze plaque
    pl_src = crop_quad(ext, 0.0, 0.5, 0.5, 1.0)
    pl_up = unsharp_srgb(lanczos3_resize(pl_src, q, q), amount=0.58, passes=2)
    pl_lin = np.clip(srgb_decode(pl_up), np.float32(0.032), np.float32(0.84))
    pl_lum = luma_rgb(pl_up)
    pl_blur = box_blur_3x3(box_blur_3x3(pl_lum))
    pl_hi = np.clip((pl_lum - pl_blur) * np.float32(2.6) + ss_np(0.38, 0.66, pl_lum) * np.float32(0.55), -0.4, 1.0)
    # Verdigris patina mask: green-cyan oxidized crevices where G significantly exceeds R
    verdigris = ss_np(0.015, 0.095, pl_up[:, :, 1] - pl_up[:, :, 0])
    fine_b = hash_noise_2d(q, q, 384, 384, 3301)

    pl_lin *= (np.float32(0.95) + np.float32(0.10) * fine_b[:, :, None])
    alb[q:, :q] = np.clip(pl_lin, 0.032, 0.85)
    # Raised burnished brass text = smooth metallic (r=0.25, m=0.88); dark bronze field (r=0.38, m=0.80); verdigris = matte oxide (r=0.78, m=0.14)!
    brass_mask = ss_np(0.36, 0.64, pl_lum) * (np.float32(1.0) - verdigris)
    rough[q:, :q] = np.clip(np.float32(0.38) - brass_mask * np.float32(0.13) + verdigris * np.float32(0.42), 0.22, 0.84)
    metal[q:, :q] = np.clip((np.float32(0.80) + brass_mask * np.float32(0.10)) * (np.float32(1.0) - verdigris * np.float32(0.82)), 0.12, 0.92)
    ao[q:, :q] = np.clip(np.float32(0.82) + brass_mask * np.float32(0.18) - verdigris * np.float32(0.18), 0.50, 1.0)
    height[q:, :q] = pl_hi * np.float32(0.48) - verdigris * np.float32(0.14) + (fine_b - np.float32(0.5)) * np.float32(0.06)

    # TR: Aged bronze beveled frame molding
    b_alb, b_r, b_m, b_ao, b_h = synth_brushed_metal_tile(q, q, base_hex='#5b4730', rough_mid=0.34, metal_val=0.84, seed=3305)
    alb[q:, q:] = b_alb
    rough[q:, q:] = b_r
    metal[q:, q:] = b_m
    ao[q:, q:] = b_ao
    height[q:, q:] = b_h

    # BL: Carved Beaux-Arts Colusa sandstone rosette & dentil frieze
    st_src = crop_quad(ext, 0.0, 0.0, 0.5, 0.5)
    st_up = unsharp_srgb(lanczos3_resize(st_src, q, q), amount=0.50, passes=2)
    st_lin = clamp_dielectric_linear(srgb_decode(st_up), lo=0.04, hi=0.80)
    st_lum = luma_rgb(st_up)
    st_fine = hash_noise_2d(q, q, 400, 400, 3309)
    st_lin *= (np.float32(0.95) + np.float32(0.10) * st_fine[:, :, None])
    alb[:q, :q] = clamp_dielectric_linear(st_lin, lo=0.04, hi=0.80)
    rough[:q, :q] = np.clip(np.float32(0.76) + (np.float32(1.0) - st_lum) * np.float32(0.14), 0.68, 0.92)
    metal[:q, :q] = np.float32(0.0)
    ao[:q, :q] = np.clip(np.float32(0.60) + st_lum * np.float32(0.42), 0.45, 1.0)
    height[:q, :q] = st_lum * np.float32(0.58) + (st_fine - np.float32(0.5)) * np.float32(0.08)

    # BR: Clean dressed Colusa sandstone ashlar for plinth sides/back (pure ashlar block zone below dentil band!)
    ash_src = crop_quad(ext, 0.04, 0.01, 0.46, 0.12)
    ash_up = unsharp_srgb(lanczos3_resize(ash_src, q, q), amount=0.35, passes=2)
    ash_lin = clamp_dielectric_linear(srgb_decode(ash_up), lo=0.04, hi=0.80)
    ash_lum = luma_rgb(ash_up)
    alb[:q, q:] = ash_lin * (np.float32(0.95) + np.float32(0.10) * st_fine[:, :, None])
    rough[:q, q:] = np.clip(np.float32(0.78) + (np.float32(0.5) - st_fine) * np.float32(0.08), 0.70, 0.90)
    metal[:q, q:] = np.float32(0.0)
    ao[:q, q:] = np.clip(np.float32(0.84) + ash_lum * np.float32(0.16), 0.70, 1.0)
    height[:q, q:] = ash_lum * np.float32(0.24) + (st_fine - np.float32(0.5)) * np.float32(0.10)

    nrm = scharr_normal(height, strength=4.5)
    return alb, rough, metal, ao, nrm


def build_atlas_market_stall(masters):
    """Full 4096x4096 composite PBR atlas for ferryMarketStall-v1.glb.
    Layout (Blender UV, 4 columns x 4 rows of 1024 px tiles, bottom half merged 1024x2048):
      Row 3 (v in [0.75..1.00]):
        [0.00..0.25]: Chalkboards (`ARTISAN SOURDOUGH` & `PACIFIC RAW BAR`)
        [0.25..0.50]: 4 Enamel/Bronze Merchant Blade Signs
        [0.50..0.75]: Emerald & Cream Glazed Subway Tiles + Brushed Brass Trim
        [0.75..1.00]: Riveted Gunmetal Perforated Steel Folding Lattice Gate
      Row 2 (v in [0.50..0.75]):
        [0.00..0.25]: Golden Sourdough Loaves, Braids & Croissants in Wicker Baskets
        [0.25..0.50]: Lush California Flower Bouquets (dahlias, sunflowers, hydrangeas)
        [0.50..0.75]: Artisan Cheese Wheels & Racked Wine Bottles on Honey-Oak Shelves
        [0.75..1.00]: Dark Oiled American Walnut Counter Cabinetry
      Rows 0-1 (v in [0.00..0.50]):
        [0.00..0.25]: Honed Veined Carrara Marble Countertop Slab
        [0.25..0.50]: Brushed Chrome / Stainless Steel (2-group espresso machine)
        [0.50..0.75]: Warm Brushed Architectural Brass / Bronze (vitrine mullions, footrail)
        [0.75..1.00]: Clear Low-Iron Tempered Vitrine Glass
    """
    H = W = ATLAS_PX
    t = H // 4  # 1024 px
    h2 = H // 2  # 2048 px
    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.60, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    sig = masters['signage']
    gds = masters['goods']

    def put_tile(col_i, row_i, ta, tr, tm, tao, th):
        y0, y1 = row_i * t, (row_i + 1) * t
        x0, x1 = col_i * t, (col_i + 1) * t
        alb[y0:y1, x0:x1] = ta
        rough[y0:y1, x0:x1] = tr
        metal[y0:y1, x0:x1] = tm
        ao[y0:y1, x0:x1] = tao
        height[y0:y1, x0:x1] = th

    # (0, 3): Twin walnut-framed chalkboards
    cb = unsharp_srgb(lanczos3_resize(crop_quad(sig, 0.0, 0.5, 0.5, 1.0), t, t), amount=0.52, passes=2)
    cb_lin = clamp_dielectric_linear(srgb_decode(cb), lo=0.032, hi=0.82)
    cb_lum = luma_rgb(cb)
    # Warm brown frame vs cool dark slate interior
    is_frame = ss_np(0.05, 0.14, cb[:, :, 0] - cb[:, :, 2])
    cb_fine = hash_noise_2d(t, t, 256, 256, 4401)
    put_tile(
        0, 3,
        cb_lin,
        np.clip(np.float32(0.86) - is_frame * np.float32(0.42) + (cb_fine - np.float32(0.5)) * np.float32(0.05), 0.38, 0.92),
        np.zeros((t, t), dtype=np.float32),
        np.clip(np.float32(0.88) + is_frame * np.float32(0.08), 0.78, 1.0),
        is_frame * np.float32(0.28) + (cb_fine - np.float32(0.5)) * np.float32(0.05),
    )

    # (1, 3): 4 Enamel / Bronze Merchant Blade Signs
    bs = unsharp_srgb(lanczos3_resize(crop_quad(sig, 0.5, 0.5, 1.0, 1.0), t, t), amount=0.55, passes=2)
    bs_lin = clamp_dielectric_linear(srgb_decode(bs), lo=0.032, hi=0.84)
    bs_lum = luma_rgb(bs)
    bs_blur = box_blur_3x3(box_blur_3x3(bs_lum))
    bs_fine = hash_noise_2d(t, t, 256, 256, 4402)
    put_tile(
        1, 3,
        bs_lin,
        np.clip(np.float32(0.32) + (np.float32(0.5) - bs_fine) * np.float32(0.08), 0.24, 0.48),
        np.zeros((t, t), dtype=np.float32),
        np.clip(np.float32(0.86) + bs_lum * np.float32(0.14), 0.72, 1.0),
        (bs_lum - bs_blur) * np.float32(0.85) + (bs_fine - np.float32(0.5)) * np.float32(0.04),
    )

    # (2, 3): Emerald & Cream Crackle-Glazed Subway Tiles + Brushed Brass Trim
    tl = unsharp_srgb(lanczos3_resize(crop_quad(sig, 0.5, 0.0, 1.0, 0.5), t, t), amount=0.50, passes=2)
    # Gentle warm interior albedo lift so the glazed tile backsplash catches warm evening light cleanly
    tl_lin = clamp_dielectric_linear(
        srgb_decode(tl) * np.array([1.16, 1.13, 1.05], dtype=np.float32), lo=0.032, hi=0.84,
    )
    tl_lum = luma_rgb(tl)
    tl_blur = box_blur_3x3(box_blur_3x3(box_blur_3x3(tl_lum)))
    grout_t = ss_np(-0.02, -0.14, tl_lum - tl_blur)
    # Horizontal brushed brass trim band sits at v ~ 0.44..0.49 inside BR quadrant
    yy_t = np.linspace(0.0, 1.0, t, dtype=np.float32)[:, None]
    is_brass_bar = ((yy_t >= 0.425) & (yy_t <= 0.488)).astype(np.float32) * np.ones((1, t), dtype=np.float32)
    put_tile(
        2, 3,
        tl_lin,
        np.clip(np.float32(0.16) + grout_t * np.float32(0.68) + is_brass_bar * np.float32(0.10), 0.14, 0.88),
        np.zeros((t, t), dtype=np.float32),  # tile material slot is dielectric `:stone`; 3D brass bar uses `:metal` slot!
        np.clip(np.float32(0.96) - grout_t * np.float32(0.36), 0.50, 1.0),
        (tl_lum - tl_blur) * np.float32(0.65) - grout_t * np.float32(0.38) + is_brass_bar * np.float32(0.22),
    )

    # (3, 3): Weathered Dark Gunmetal-Bronze Riveted Perforated Steel Folding Lattice Gate
    gt = unsharp_srgb(lanczos3_resize(crop_quad(gds, 0.5, 0.0, 1.0, 0.5), t, t), amount=0.55, passes=2)
    gt_lum = luma_rgb(gt)
    is_void = ss_np(0.08, 0.02, gt_lum)
    gt_lin = np.clip(srgb_decode(gt), np.float32(0.025), np.float32(0.68))
    gt_blur = box_blur_3x3(box_blur_3x3(gt_lum))
    rivet = ss_np(0.05, 0.18, gt_lum - gt_blur) * (np.float32(1.0) - is_void)
    put_tile(
        3, 3,
        gt_lin,
        np.clip(np.float32(0.42) - rivet * np.float32(0.14) + is_void * np.float32(0.52), 0.26, 0.95),
        np.clip(np.float32(0.82) * (np.float32(1.0) - is_void), 0.0, 0.88),
        np.clip(np.float32(0.92) * (np.float32(1.0) - is_void * np.float32(0.88)), 0.10, 1.0),
        (np.float32(1.0) - is_void) * np.float32(0.35) + rivet * np.float32(0.32) - is_void * np.float32(0.50),
    )

    # (0, 2): Golden Sourdough Loaves, Braids & Croissants in Wicker Baskets
    # Gently brightened warm pastry vitrine albedo so golden loaves read warmly in evening light (`interior3`)
    br = unsharp_srgb(lanczos3_resize(crop_quad(gds, 0.0, 0.5, 0.5, 1.0), t, t), amount=0.52, passes=2)
    br_lin = clamp_dielectric_linear(
        srgb_decode(br) * np.array([1.24, 1.18, 1.05], dtype=np.float32), lo=0.036, hi=0.84,
    )
    br_lum = luma_rgb(br)
    br_blur = box_blur_3x3(box_blur_3x3(br_lum))
    put_tile(
        0, 2,
        br_lin,
        np.clip(np.float32(0.68) - ss_np(0.55, 0.85, br_lum) * np.float32(0.14), 0.52, 0.84),
        np.zeros((t, t), dtype=np.float32),
        np.clip(np.float32(0.68) + br_lum * np.float32(0.32), 0.52, 1.0),
        br_lum * np.float32(0.42) + (br_lum - br_blur) * np.float32(0.65),
    )

    # (1, 2): Lush California Flower Bouquets (dahlias, sunflowers, hydrangeas, eucalyptus)
    fl = unsharp_srgb(lanczos3_resize(crop_quad(gds, 0.5, 0.5, 1.0, 1.0), t, t), amount=0.48, passes=2)
    fl_lin = clamp_dielectric_linear(
        srgb_decode(fl) * np.array([1.14, 1.11, 1.04], dtype=np.float32), lo=0.034, hi=0.84,
    )
    fl_lum = luma_rgb(fl)
    fl_blur = box_blur_3x3(box_blur_3x3(fl_lum))
    put_tile(
        1, 2,
        fl_lin,
        np.clip(np.float32(0.84) - fl_lum * np.float32(0.08), 0.72, 0.90),
        np.zeros((t, t), dtype=np.float32),
        np.clip(np.float32(0.62) + fl_lum * np.float32(0.38), 0.48, 1.0),
        fl_lum * np.float32(0.36) + (fl_lum - fl_blur) * np.float32(0.55),
    )

    # (2, 2): Artisan Cheese Wheels & Racked Wine Bottles on Honey-Oak Shelves
    cw = unsharp_srgb(lanczos3_resize(crop_quad(gds, 0.0, 0.0, 0.5, 0.5), t, t), amount=0.50, passes=2)
    cw_lin = clamp_dielectric_linear(
        srgb_decode(cw) * np.array([1.22, 1.16, 1.04], dtype=np.float32), lo=0.036, hi=0.84,
    )
    cw_lum = luma_rgb(cw)
    cw_blur = box_blur_3x3(box_blur_3x3(cw_lum))
    # Dark glossy wine bottles on right half of BL quadrant get smoother specular!
    xx_c = np.linspace(0.0, 1.0, t, dtype=np.float32)[None, :]
    is_bottle = ((xx_c > 0.54) & (cw_lum < 0.28)).astype(np.float32)
    put_tile(
        2, 2,
        cw_lin,
        np.clip(np.float32(0.54) - is_bottle * np.float32(0.34), 0.18, 0.72),
        np.zeros((t, t), dtype=np.float32),
        np.clip(np.float32(0.70) + cw_lum * np.float32(0.30), 0.54, 1.0),
        cw_lum * np.float32(0.32) + (cw_lum - cw_blur) * np.float32(0.50),
    )

    # (3, 2): Dark Oiled American Walnut Counter Cabinetry
    put_tile(3, 2, *synth_walnut_tile(t, t, seed=4411))

    # Bottom half (rows 0..1 -> 2048 px tall x 1024 px wide each)
    def put_half(col_i, ta, tr, tm, tao, th):
        x0, x1 = col_i * t, (col_i + 1) * t
        alb[:h2, x0:x1] = ta
        rough[:h2, x0:x1] = tr
        metal[:h2, x0:x1] = tm
        ao[:h2, x0:x1] = tao
        height[:h2, x0:x1] = th

    put_half(0, *synth_carrara_marble_tile(h2, t, seed=4421))
    put_half(1, *synth_brushed_metal_tile(h2, t, base_hex='#dce0e4', rough_mid=0.22, metal_val=0.90, seed=4422))
    put_half(2, *synth_brushed_metal_tile(h2, t, base_hex='#b89758', rough_mid=0.27, metal_val=0.88, seed=4423))
    put_half(3, *synth_clear_glass_tile(h2, t))

    nrm = scharr_normal(height, strength=4.0)
    return alb, rough, metal, ao, nrm


def build_atlas_bay_patio(masters):
    """Full 4096x4096 composite PBR atlas for ferryBayPatio-v1.glb.
    Layout (Blender UV):
      - TL [0.00..0.50, 0.50..1.00] (2048x2048): Weathered Cedar Pergola Slats (left half of BR exterior atlas)
      - TR [0.50..1.00, 0.50..1.00] (2048x2048): Navy & Cream Striped Sunbrella Canvas (right half of BR exterior atlas)
      - BL [0.00..0.50, 0.00..0.50] (2048x2048): Coastal-Weathered Aluminum `FERRY PLAZA / GATES B-G` Sign (TR exterior atlas)
      - BR [0.50..1.00, 0.00..0.50] (2048x2048):
          * [0.50..0.75, 0.25..0.50] (1024x1024): Brushed Stainless Steel (patio heater)
          * [0.75..1.00, 0.25..0.50] (1024x1024): Coastal Charcoal-Green Powder-Coated Bistro Metal
          * [0.50..1.00, 0.00..0.25] (2048x1024): Weathered Gunmetal Cast-Iron / Steel Brackets & Post
    """
    H = W = ATLAS_PX
    q = H // 2
    t = H // 4
    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.65, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    ext = masters['exterior']

    # TL: Weathered Cedar Pergola Slats (u in [0.502..0.746], v in [0.002..0.498] of exterior atlas)
    ced_src = crop_quad(ext, 0.504, 0.004, 0.744, 0.496)
    ced_up = unsharp_srgb(lanczos3_resize(ced_src, q, q), amount=0.50, passes=2)
    ced_lin = clamp_dielectric_linear(srgb_decode(ced_up), lo=0.04, hi=0.76)
    ced_lum = luma_rgb(ced_up)
    ced_blur = box_blur_3x3(box_blur_3x3(ced_lum))
    ced_fine = hash_noise_2d(q, q, 64, 512, 5501)
    alb[q:, :q] = clamp_dielectric_linear(ced_lin * (np.float32(0.95) + np.float32(0.10) * ced_fine[:, :, None]), lo=0.04, hi=0.76)
    rough[q:, :q] = np.clip(np.float32(0.65) + (np.float32(0.5) - ced_lum) * np.float32(0.14), 0.56, 0.80)
    metal[q:, :q] = np.float32(0.0)
    ao[q:, :q] = np.clip(np.float32(0.68) + ced_lum * np.float32(0.32), 0.48, 1.0)
    height[q:, :q] = ced_lum * np.float32(0.42) + (ced_lum - ced_blur) * np.float32(0.55) + (ced_fine - np.float32(0.5)) * np.float32(0.08)

    # TR: Navy & Cream Striped Sunbrella Canvas (u in [0.754..0.996], v in [0.002..0.498] of exterior atlas)
    can_src = crop_quad(ext, 0.754, 0.004, 0.996, 0.496)
    can_up = unsharp_srgb(lanczos3_resize(can_src, q, q), amount=0.42, passes=2)
    can_lin = clamp_dielectric_linear(srgb_decode(can_up), lo=0.036, hi=0.80)
    # 4K woven duck-canvas over-under thread weave
    yy_c = np.arange(q, dtype=np.float32)[:, None]
    xx_c = np.arange(q, dtype=np.float32)[None, :]
    weave = (np.sin(xx_c * np.float32(0.85)) * np.cos(yy_c * np.float32(0.425))
             + np.sin(yy_c * np.float32(0.85)) * np.cos(xx_c * np.float32(0.425))) * np.float32(0.5)
    alb[q:, q:] = clamp_dielectric_linear(can_lin * (np.float32(1.0) + weave[:, :, None] * np.float32(0.035)), lo=0.035, hi=0.82)
    rough[q:, q:] = np.clip(np.float32(0.87) + weave * np.float32(0.03), 0.84, 0.92)
    metal[q:, q:] = np.float32(0.0)
    ao[q:, q:] = np.clip(np.float32(0.95) + weave * np.float32(0.05), 0.88, 1.0)
    height[q:, q:] = weave * np.float32(0.14)

    # BL: Coastal-weathered aluminum `FERRY PLAZA • BAY TRAIL • FERRY GATES B–G • PUBLIC MARKETPLACE` sign
    sgn_src = crop_quad(ext, 0.502, 0.502, 0.998, 0.998)
    sgn_up = unsharp_srgb(lanczos3_resize(sgn_src, q, q), amount=0.55, passes=2)
    sgn_lin = clamp_dielectric_linear(srgb_decode(sgn_up), lo=0.032, hi=0.84)
    sgn_lum = luma_rgb(sgn_up)
    sgn_blur = box_blur_3x3(box_blur_3x3(sgn_lum))
    # Detect bolt rust streaks (warm orange-brown) and crazing/chipped silver borders
    rust_m = ss_np(0.06, 0.22, sgn_up[:, :, 0] - sgn_up[:, :, 2]) * ss_np(0.55, 0.18, sgn_lum)
    alb[:q, :q] = sgn_lin
    rough[:q, :q] = np.clip(np.float32(0.40) + rust_m * np.float32(0.42) - ss_np(0.75, 0.92, sgn_lum) * np.float32(0.06), 0.30, 0.88)
    metal[:q, :q] = np.float32(0.0)  # sign is in `:painted-metal` dielectric paint layer
    ao[:q, :q] = np.clip(np.float32(0.92) - rust_m * np.float32(0.18), 0.65, 1.0)
    height[:q, :q] = (sgn_lum - sgn_blur) * np.float32(0.45) + rust_m * np.float32(0.18)

    # BR sub-tiles
    # [0.50..0.75, 0.25..0.50]: Brushed stainless patio heater
    st_a, st_r, st_m, st_ao, st_h = synth_brushed_metal_tile(t, t, base_hex='#d0d6db', rough_mid=0.26, metal_val=0.90, seed=5510)
    alb[t:q, q:q + t] = st_a
    rough[t:q, q:q + t] = st_r
    metal[t:q, q:q + t] = st_m
    ao[t:q, q:q + t] = st_ao
    height[t:q, q:q + t] = st_h

    # [0.75..1.00, 0.25..0.50]: Coastal charcoal-green powder-coated bistro tables/chairs
    bi_a, bi_r, bi_m, bi_ao, bi_h = synth_bistro_enamel_tile(t, t, base_hex='#2f3c33', rough_mid=0.44, seed=5511)
    alb[t:q, q + t:] = bi_a
    rough[t:q, q + t:] = bi_r
    metal[t:q, q + t:] = bi_m
    ao[t:q, q + t:] = bi_ao
    height[t:q, q + t:] = bi_h

    # [0.50..1.00, 0.00..0.25]: Dark gunmetal cast-iron / steel structural shoes, brackets & sign post
    ir_a, ir_r, ir_m, ir_ao, ir_h = synth_dark_iron_tile(t, q, base_hex='#2b2f32', rough_mid=0.45, metal_val=0.80, seed=5512)
    alb[:t, q:] = ir_a
    rough[:t, q:] = ir_r
    metal[:t, q:] = ir_m
    ao[:t, q:] = ir_ao
    height[:t, q:] = ir_h

    nrm = scharr_normal(height, strength=4.2)
    return alb, rough, metal, ao, nrm


def build_atlas_gourmet_counter(masters):
    """Full 4096x4096 composite PBR atlas for ferryGourmetCounter-v1.glb.
    Layout (Blender UV v=0 bottom, v=1 top):
      - TL [0.00..0.50, 0.5625..1.00] (2048x1792): Stocked pastry, sourdough, tart & cheese shelves
      - TR [0.50..1.00, 0.5625..1.00] (2048x1792): White glazed ceramic subway tile + oak-framed
                                                   `BAY BAKERY & ESPRESSO` slate chalkboard
      - ML [0.00..0.50, 0.125..0.5625] (2048x1792):
          * Upper [0.4219..0.5625] (2048x576): Veined white Carrara marble countertop slab
          * Lower [0.1250..0.4219] (2048x1216): Tightly spaced vertical golden honey-oak slats
      - MR [0.50..1.00, 0.125..0.5625] (2048x1792): Honey-oak gourmet pantry & espresso bar shelving
      - Bottom Hardware Strip [0.00..1.00, 0.00..0.125] (4096x512):
          * [0.00..0.25]: Brushed stainless steel (commercial dual-group espresso machine)
          * [0.25..0.50]: Gleaming architectural brass (footrail, showcase mullions, spotlight bezels)
          * [0.50..0.75]: Dark architectural bronze (canopy header rail, pilasters, toe-kick)
          * [0.75..1.00, 0.0625..0.125]: Clear low-iron tempered pastry showcase glass
          * [0.75..0.875, 0.00..0.0625]: Glazed porcelain espresso cups
          * [0.875..1.00, 0.00..0.0625]: Warm recessed soffit spotlight diffuser lens
    """
    H = W = ATLAS_PX
    y_hw = H // 8         # 512 px (v = 0.125)
    y_mid = y_hw + (H - y_hw) // 2  # 2304 px (v = 0.5625)
    h_q = H - y_mid       # 1792 px
    x_mid = W // 2        # 2048 px
    t = W // 4            # 1024 px

    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.65, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    gc = masters['gourmet']

    # 1. TL: Stocked artisan bakery pastry, sourdough, fruit tart & cheese display shelves
    #    Calibrated dielectric albedo (`0.68x` linear, hi `0.58`) so bright golden pastries & white
    #    ceramic platters keep rich crust detail under 1F alcove spotlights with ZERO `#ffffff` blowout!
    tl_src = crop_quad(gc, 0.000, 0.500, 0.500, 1.000)
    tl_up = unsharp_srgb(lanczos3_resize(tl_src, h_q, x_mid), amount=0.52, passes=2)
    tl_lin = clamp_dielectric_linear(
        srgb_decode(tl_up) * np.array([0.70, 0.66, 0.60], dtype=np.float32), lo=0.030, hi=0.56,
    )
    tl_lum = luma_rgb(tl_up)
    tl_sat = np.max(tl_up, axis=2) - np.min(tl_up, axis=2)
    tl_blur = box_blur_3x3(box_blur_3x3(tl_lum))
    is_marble_platter = ss_np(0.62, 0.80, tl_lum) * (np.float32(1.0) - ss_np(0.04, 0.14, tl_sat))
    alb[y_mid:, :x_mid] = tl_lin
    rough[y_mid:, :x_mid] = np.clip(
        np.float32(0.64) - is_marble_platter * np.float32(0.42) + (np.float32(0.5) - tl_lum) * np.float32(0.10),
        0.18, 0.84,
    )
    metal[y_mid:, :x_mid] = np.float32(0.0)
    ao[y_mid:, :x_mid] = np.clip(np.float32(0.58) + tl_lum * np.float32(0.42), 0.46, 1.0)
    height[y_mid:, :x_mid] = (
        (np.float32(1.0) - is_marble_platter) * np.float32(0.28)
        + (tl_lum - tl_blur) * np.float32(0.95)
        + tl_lum * np.float32(0.22)
    )

    # 2. TR: White glazed ceramic subway tile wall + oak-framed `BAY BAKERY & ESPRESSO` slate chalkboard
    tr_src = crop_quad(gc, 0.500, 0.500, 1.000, 1.000)
    tr_up = unsharp_srgb(lanczos3_resize(tr_src, h_q, x_mid), amount=0.55, passes=2)
    tr_lin = clamp_dielectric_linear(
        srgb_decode(tr_up) * np.array([0.74, 0.72, 0.69], dtype=np.float32), lo=0.028, hi=0.62,
    )
    tr_lum = luma_rgb(tr_up)
    tr_blur = box_blur_3x3(box_blur_3x3(box_blur_3x3(tr_lum)))
    tr_fine = hash_noise_2d(h_q, x_mid, 384, 384, 6601)
    # Exact chalkboard slate mask inside TR (`x_rel 84..427, y_rel 140..359` out of 512x512)
    yy_r = np.linspace(0.0, 1.0, h_q, dtype=np.float32)[:, None]
    xx_r = np.linspace(0.0, 1.0, x_mid, dtype=np.float32)[None, :]
    in_slate = ((xx_r >= 84.0 / 512.0) & (xx_r <= 427.0 / 512.0)
                & (yy_r >= 140.0 / 512.0) & (yy_r <= 359.0 / 512.0)).astype(np.float32)
    in_frame_box = ((xx_r >= 72.0 / 512.0) & (xx_r <= 439.0 / 512.0)
                    & (yy_r >= 128.0 / 512.0) & (yy_r <= 371.0 / 512.0)).astype(np.float32)
    in_oak_frame = np.clip(in_frame_box - in_slate, 0.0, 1.0)
    in_tile = np.clip(np.float32(1.0) - in_frame_box, 0.0, 1.0)
    grout = ss_np(-0.015, -0.095, tr_lum - tr_blur) * in_tile
    alb[y_mid:, x_mid:] = tr_lin
    rough[y_mid:, x_mid:] = np.clip(
        in_tile * (np.float32(0.18) + grout * np.float32(0.64))
        + in_oak_frame * (np.float32(0.46) + (tr_fine - np.float32(0.5)) * np.float32(0.08))
        + in_slate * (np.float32(0.86) + (tr_fine - np.float32(0.5)) * np.float32(0.05)),
        0.16, 0.92,
    )
    metal[y_mid:, x_mid:] = np.float32(0.0)
    ao[y_mid:, x_mid:] = np.clip(
        in_tile * (np.float32(0.96) - grout * np.float32(0.32))
        + in_oak_frame * np.float32(0.90)
        + in_slate * np.float32(0.88),
        0.52, 1.0,
    )
    height[y_mid:, x_mid:] = (
        in_tile * ((tr_lum - tr_blur) * np.float32(0.55) - grout * np.float32(0.38))
        + in_oak_frame * (np.float32(0.30) + (tr_fine - np.float32(0.5)) * np.float32(0.06))
        + in_slate * ((tr_fine - np.float32(0.5)) * np.float32(0.04) + (tr_lum - tr_blur) * np.float32(0.18))
    )

    # 3. ML: Upper pure Carrara marble slab (`y_slat..y_mid`, 576 px) + Lower pure vertical golden honey-oak slats (`y_hw..y_slat`, 1216 px)
    h_slat = 1216
    y_slat = y_hw + h_slat   # 1728 px (v = 0.421875)
    h_marb = y_mid - y_slat  # 576 px

    # 3a. Pure veined Carrara marble countertop slab (cropped cleanly from GC BL v 0.374..0.496)
    mb_src = crop_quad(gc, 0.004, 0.374, 0.496, 0.496)
    mb_up = unsharp_srgb(lanczos3_resize(mb_src, h_marb, x_mid), amount=0.40, passes=2)
    mb_lin = clamp_dielectric_linear(
        srgb_decode(mb_up) * np.array([0.76, 0.76, 0.77], dtype=np.float32), lo=0.045, hi=0.62,
    )
    mb_lum = luma_rgb(mb_up)
    mb_fine = hash_noise_2d(h_marb, x_mid, 160, 320, 6602)
    alb[y_slat:y_mid, :x_mid] = mb_lin
    rough[y_slat:y_mid, :x_mid] = np.clip(
        np.float32(0.18) + (np.float32(0.92) - mb_lum) * np.float32(0.14) + (mb_fine - np.float32(0.5)) * np.float32(0.04),
        0.15, 0.32,
    )
    metal[y_slat:y_mid, :x_mid] = np.float32(0.0)
    ao[y_slat:y_mid, :x_mid] = np.clip(np.float32(0.92) + mb_lum * np.float32(0.08), 0.84, 1.0)
    height[y_slat:y_mid, :x_mid] = mb_lum * np.float32(0.12) + (mb_fine - np.float32(0.5)) * np.float32(0.03)

    # 3b. Tightly spaced vertical golden honey-oak counter slats (cropped cleanly from GC BL v 0.004..0.318)
    sl_src = crop_quad(gc, 0.004, 0.004, 0.496, 0.318)
    sl_up = unsharp_srgb(lanczos3_resize(sl_src, h_slat, x_mid), amount=0.52, passes=2)
    sl_lin = clamp_dielectric_linear(srgb_decode(sl_up), lo=0.036, hi=0.80)
    sl_lum = luma_rgb(sl_up)
    sl_blur = box_blur_3x3(box_blur_3x3(sl_lum))
    sl_fine = hash_noise_2d(h_slat, x_mid, 64, 512, 6603)
    slat_groove = ss_np(0.32, 0.14, sl_lum)
    alb[y_hw:y_slat, :x_mid] = clamp_dielectric_linear(
        sl_lin * (np.float32(0.96) + np.float32(0.08) * sl_fine[:, :, None]), lo=0.036, hi=0.80,
    )
    rough[y_hw:y_slat, :x_mid] = np.clip(
        np.float32(0.46) + slat_groove * np.float32(0.32) + (sl_fine - np.float32(0.5)) * np.float32(0.08),
        0.38, 0.84,
    )
    metal[y_hw:y_slat, :x_mid] = np.float32(0.0)
    ao[y_hw:y_slat, :x_mid] = np.clip(np.float32(0.96) - slat_groove * np.float32(0.52), 0.36, 1.0)
    height[y_hw:y_slat, :x_mid] = (
        sl_lum * np.float32(0.65)
        + (sl_lum - sl_blur) * np.float32(0.85)
        - slat_groove * np.float32(0.45)
        + (sl_fine - np.float32(0.5)) * np.float32(0.06)
    )

    # 4. MR: Honey-oak gourmet pantry & espresso bar back shelving (olive oil bottles, jars, cups, copper, baskets)
    #    Calibrated dielectric albedo (`0.66x` linear, hi `0.56`) so white jars & wood shelves stay richly modeled.
    mr_src = crop_quad(gc, 0.500, 0.000, 1.000, 0.500)
    mr_up = unsharp_srgb(lanczos3_resize(mr_src, h_q, x_mid), amount=0.52, passes=2)
    mr_lin = clamp_dielectric_linear(
        srgb_decode(mr_up) * np.array([0.68, 0.64, 0.58], dtype=np.float32), lo=0.030, hi=0.56,
    )
    mr_lum = luma_rgb(mr_up)
    mr_blur = box_blur_3x3(box_blur_3x3(mr_lum))
    mr_sat = np.max(mr_up, axis=2) - np.min(mr_up, axis=2)
    is_glass_jar = ss_np(0.28, 0.12, mr_lum)
    is_cup = ss_np(0.74, 0.88, mr_lum) * (np.float32(1.0) - ss_np(0.04, 0.14, mr_sat))
    alb[y_hw:y_mid, x_mid:] = mr_lin
    rough[y_hw:y_mid, x_mid:] = np.clip(
        np.float32(0.56) - is_glass_jar * np.float32(0.34) - is_cup * np.float32(0.36),
        0.16, 0.84,
    )
    metal[y_hw:y_mid, x_mid:] = np.float32(0.0)
    ao[y_hw:y_mid, x_mid:] = np.clip(np.float32(0.64) + mr_lum * np.float32(0.36), 0.48, 1.0)
    height[y_hw:y_mid, x_mid:] = mr_lum * np.float32(0.34) + (mr_lum - mr_blur) * np.float32(0.72)

    # 5. Bottom 512 px hardware/metal/glass strip (`y in [0..512]`)
    def put_hw(x0, x1, y0, y1, ta, tr, tm, tao, th):
        alb[y0:y1, x0:x1] = ta
        rough[y0:y1, x0:x1] = tr
        metal[y0:y1, x0:x1] = tm
        ao[y0:y1, x0:x1] = tao
        height[y0:y1, x0:x1] = th

    # [0.00..0.25]: Brushed stainless steel (commercial dual-group espresso machine)
    put_hw(0, t, 0, y_hw, *synth_brushed_metal_tile(y_hw, t, base_hex='#dce0e4', rough_mid=0.22, metal_val=0.88, seed=6611))
    # [0.25..0.50]: Gleaming architectural brass (footrail, showcase mullions, spotlight bezels)
    put_hw(t, 2 * t, 0, y_hw, *synth_brushed_metal_tile(y_hw, t, base_hex='#cfa454', rough_mid=0.24, metal_val=0.90, seed=6612))
    # [0.50..0.75]: Dark architectural bronze (canopy rail, pilasters, recessed toe-kick, hopper collar)
    put_hw(2 * t, 3 * t, 0, y_hw, *synth_brushed_metal_tile(y_hw, t, base_hex='#362d26', rough_mid=0.36, metal_val=0.84, seed=6613))
    # [0.75..1.00, top half]: Clear low-iron tempered pastry showcase glass (`rough = 0.08`)
    y_gh = y_hw // 2
    g_alb = np.broadcast_to(lin_hex('#8ea8b2')[None, None, :], (y_hw - y_gh, W - 3 * t, 3)).copy()
    put_hw(3 * t, W, y_gh, y_hw, g_alb, np.full((y_hw - y_gh, W - 3 * t), 0.08, dtype=np.float32),
           np.zeros((y_hw - y_gh, W - 3 * t), dtype=np.float32), np.ones((y_hw - y_gh, W - 3 * t), dtype=np.float32),
           np.zeros((y_hw - y_gh, W - 3 * t), dtype=np.float32))
    # [0.75..0.875, bottom half]: Glazed porcelain espresso cups (left) + clean solid golden honey-oak grain (right)
    x_sp = 3 * t + t // 2
    x_oak = 3 * t + t // 4
    c_alb = np.broadcast_to(lin_hex('#ece8df')[None, None, :], (y_gh, x_oak - 3 * t, 3)).copy()
    put_hw(3 * t, x_oak, 0, y_gh, c_alb, np.full((y_gh, x_oak - 3 * t), 0.16, dtype=np.float32),
           np.zeros((y_gh, x_oak - 3 * t), dtype=np.float32), np.ones((y_gh, x_oak - 3 * t), dtype=np.float32),
           np.zeros((y_gh, x_oak - 3 * t), dtype=np.float32))
    # Clean ungrooved golden honey-oak timber grain for soffit, chalkboard miter frame & pantry shelf ledges!
    oh_w = x_sp - x_oak
    gy_o = hash_noise_2d(y_gh, oh_w, 8, 48, 6618)
    gf_o = hash_noise_2d(y_gh, oh_w, 32, 240, 6619)
    gr_o = gy_o * np.float32(0.55) + gf_o * np.float32(0.45)
    oak_lo = lin_hex('#8a5f34')
    oak_hi = lin_hex('#b88952')
    oak_a = clamp_dielectric_linear(oak_lo[None, None, :] + (oak_hi - oak_lo)[None, None, :] * gr_o[:, :, None], lo=0.04, hi=0.78)
    put_hw(x_oak, x_sp, 0, y_gh, oak_a,
           np.clip(np.float32(0.46) + (np.float32(0.5) - gr_o) * np.float32(0.12), 0.38, 0.62),
           np.zeros((y_gh, oh_w), dtype=np.float32),
           np.clip(np.float32(0.90) + gr_o * np.float32(0.10), 0.80, 1.0),
           (gr_o - np.float32(0.5)) * np.float32(0.10))
    # [0.875..1.00, bottom half]: Warm recessed soffit spotlight lens / dark roasted espresso beans
    x_bn = x_sp + (W - x_sp) // 2
    l_alb = np.broadcast_to(lin_hex('#f2d088')[None, None, :], (y_gh, x_bn - x_sp, 3)).copy()
    put_hw(x_sp, x_bn, 0, y_gh, l_alb, np.full((y_gh, x_bn - x_sp), 0.20, dtype=np.float32),
           np.zeros((y_gh, x_bn - x_sp), dtype=np.float32), np.ones((y_gh, x_bn - x_sp), dtype=np.float32),
           np.zeros((y_gh, x_bn - x_sp), dtype=np.float32))
    bn_n = hash_noise_2d(y_gh, W - x_bn, 96, 96, 6621)
    bn_a = clamp_dielectric_linear(lin_hex('#3b2213')[None, None, :] * (np.float32(0.75) + np.float32(0.50) * bn_n[:, :, None]), lo=0.032, hi=0.45)
    put_hw(x_bn, W, 0, y_gh, bn_a, np.full((y_gh, W - x_bn), 0.34, dtype=np.float32),
           np.zeros((y_gh, W - x_bn), dtype=np.float32), np.clip(np.float32(0.75) + np.float32(0.25) * bn_n, 0.55, 1.0),
           (bn_n - np.float32(0.5)) * np.float32(0.22))

    nrm = scharr_normal(height, strength=4.2)
    return alb, rough, metal, ao, nrm


def build_atlas_bistro_set(masters):
    """Full 4096x4096 composite PBR atlas for ferryBistroSet-v1.glb.
    Layout (Blender UV v=0 bottom, v=1 top):
      - TL [0.00..0.50, 0.5625..1.00] (2048x1792): Veined white Carrara marble tabletop
      - TR [0.50..1.00, 0.5625..1.00] (2048x1792): Black-and-white woven French rattan chair weave
      - ML [0.00..0.50, 0.125..0.5625] (2048x1792): Dark walnut-framed A-frame chalkboard menu sign
                                                    (`FERRY BUILDING MARKETPLACE`)
      - MR-L [0.50..0.75, 0.125..0.5625] (1024x1792): Golden honey-oak grain (chair frames & A-frame)
      - MR-R [0.75..1.00, 0.125..0.5625] (1024x1792): Sunlit yellow daisies & olive foliage bouquet
      - Bottom Hardware Strip [0.00..1.00, 0.00..0.125] (4096x512):
          * [0.00..0.25]: Gleaming brushed brass (tabletop perimeter rim & A-frame hinges)
          * [0.25..0.50]: Matte sand-cast iron (cafe table pedestal & scroll feet)
          * [0.50..0.625]: Glazed white porcelain (espresso cups & saucers)
          * [0.625..0.75]: Rich dark espresso crema
          * [0.75..1.00]: Clear architectural glass flower vase (`rough = 0.08`)
    """
    H = W = ATLAS_PX
    y_hw = H // 8                   # 512 px (v = 0.125)
    y_mid = y_hw + (H - y_hw) // 2  # 2304 px (v = 0.5625)
    h_q = H - y_mid                 # 1792 px
    x_mid = W // 2                  # 2048 px
    t = W // 4                      # 1024 px

    alb = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.65, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    ao = np.ones((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)

    bs = masters['bistro']

    # 1. TL: Veined white Carrara marble tabletop (`rough = 0.16..0.28`)
    tl_src = crop_quad(bs, 0.000, 0.500, 0.500, 1.000)
    tl_up = unsharp_srgb(lanczos3_resize(tl_src, h_q, x_mid), amount=0.40, passes=2)
    tl_lin = clamp_dielectric_linear(srgb_decode(tl_up), lo=0.05, hi=0.82)
    tl_lum = luma_rgb(tl_up)
    tl_fine = hash_noise_2d(h_q, x_mid, 256, 256, 7701)
    alb[y_mid:, :x_mid] = tl_lin
    rough[y_mid:, :x_mid] = np.clip(
        np.float32(0.16) + (np.float32(0.94) - tl_lum) * np.float32(0.16) + (tl_fine - np.float32(0.5)) * np.float32(0.04),
        0.14, 0.30,
    )
    metal[y_mid:, :x_mid] = np.float32(0.0)
    ao[y_mid:, :x_mid] = np.clip(np.float32(0.92) + tl_lum * np.float32(0.08), 0.84, 1.0)
    height[y_mid:, :x_mid] = tl_lum * np.float32(0.14) + (tl_fine - np.float32(0.5)) * np.float32(0.03)

    # 2. TR: Black-and-white woven Parisian French rattan chair pattern
    tr_src = crop_quad(bs, 0.500, 0.500, 1.000, 1.000)
    tr_up = unsharp_srgb(lanczos3_resize(tr_src, h_q, x_mid), amount=0.55, passes=2)
    tr_lin = clamp_dielectric_linear(srgb_decode(tr_up), lo=0.034, hi=0.82)
    tr_lum = luma_rgb(tr_up)
    tr_blur = box_blur_3x3(box_blur_3x3(tr_lum))
    gap = ss_np(0.18, 0.05, tr_lum)
    alb[y_mid:, x_mid:] = tr_lin
    rough[y_mid:, x_mid:] = np.clip(np.float32(0.46) + gap * np.float32(0.38), 0.40, 0.88)
    metal[y_mid:, x_mid:] = np.float32(0.0)
    ao[y_mid:, x_mid:] = np.clip(np.float32(0.96) - gap * np.float32(0.55), 0.36, 1.0)
    height[y_mid:, x_mid:] = tr_lum * np.float32(0.48) + (tr_lum - tr_blur) * np.float32(0.95) - gap * np.float32(0.42)

    # 3. ML: Dark walnut-framed A-frame chalkboard menu sign (`FERRY BUILDING MARKETPLACE`)
    ml_src = crop_quad(bs, 0.000, 0.000, 0.500, 0.500)
    ml_up = unsharp_srgb(lanczos3_resize(ml_src, h_q, x_mid), amount=0.55, passes=2)
    ml_lin = clamp_dielectric_linear(srgb_decode(ml_up), lo=0.032, hi=0.84)
    ml_lum = luma_rgb(ml_up)
    ml_blur = box_blur_3x3(box_blur_3x3(ml_lum))
    ml_fine = hash_noise_2d(h_q, x_mid, 320, 320, 7702)
    yy_m = np.linspace(0.0, 1.0, h_q, dtype=np.float32)[:, None]
    xx_m = np.linspace(0.0, 1.0, x_mid, dtype=np.float32)[None, :]
    in_slate = ((xx_m >= 26.0 / 512.0) & (xx_m <= 486.0 / 512.0)
                & (yy_m >= 26.0 / 512.0) & (yy_m <= 486.0 / 512.0)).astype(np.float32)
    in_walnut = np.float32(1.0) - in_slate
    alb[y_hw:y_mid, :x_mid] = ml_lin
    rough[y_hw:y_mid, :x_mid] = np.clip(
        in_slate * (np.float32(0.86) + (ml_fine - np.float32(0.5)) * np.float32(0.05))
        + in_walnut * (np.float32(0.44) + (ml_fine - np.float32(0.5)) * np.float32(0.08)),
        0.38, 0.92,
    )
    metal[y_hw:y_mid, :x_mid] = np.float32(0.0)
    ao[y_hw:y_mid, :x_mid] = np.clip(in_slate * np.float32(0.88) + in_walnut * np.float32(0.92), 0.72, 1.0)
    height[y_hw:y_mid, :x_mid] = (
        in_walnut * (np.float32(0.32) + (ml_fine - np.float32(0.5)) * np.float32(0.08))
        + in_slate * ((ml_fine - np.float32(0.5)) * np.float32(0.04) + (ml_lum - ml_blur) * np.float32(0.18))
    )

    # 4a. MR-Left [0.50..0.75, 0.125..0.5625]: Warm golden honey-oak grain (bentwood chairs & A-frame legs)
    ok_src = crop_quad(bs, 0.504, 0.004, 0.746, 0.496)
    ok_up = unsharp_srgb(lanczos3_resize(ok_src, h_q, t), amount=0.45, passes=2)
    ok_lin = clamp_dielectric_linear(srgb_decode(ok_up), lo=0.04, hi=0.78)
    ok_lum = luma_rgb(ok_up)
    ok_fine = hash_noise_2d(h_q, t, 64, 384, 7703)
    alb[y_hw:y_mid, x_mid:x_mid + t] = ok_lin
    rough[y_hw:y_mid, x_mid:x_mid + t] = np.clip(
        np.float32(0.46) + (np.float32(0.5) - ok_lum) * np.float32(0.14) + (ok_fine - np.float32(0.5)) * np.float32(0.06),
        0.36, 0.64,
    )
    metal[y_hw:y_mid, x_mid:x_mid + t] = np.float32(0.0)
    ao[y_hw:y_mid, x_mid:x_mid + t] = np.clip(np.float32(0.88) + ok_lum * np.float32(0.12), 0.76, 1.0)
    height[y_hw:y_mid, x_mid:x_mid + t] = ok_lum * np.float32(0.24) + (ok_fine - np.float32(0.5)) * np.float32(0.08)

    # 4b. MR-Right [0.75..1.00, 0.125..0.5625]: Sunlit yellow daisies & olive foliage bouquet
    fl_src = crop_quad(bs, 0.754, 0.004, 0.996, 0.496)
    fl_up = unsharp_srgb(lanczos3_resize(fl_src, h_q, W - x_mid - t), amount=0.50, passes=2)
    fl_lin = clamp_dielectric_linear(
        srgb_decode(fl_up) * np.array([1.12, 1.10, 1.02], dtype=np.float32), lo=0.034, hi=0.84,
    )
    fl_lum = luma_rgb(fl_up)
    fl_blur = box_blur_3x3(box_blur_3x3(fl_lum))
    alb[y_hw:y_mid, x_mid + t:] = fl_lin
    rough[y_hw:y_mid, x_mid + t:] = np.clip(np.float32(0.72) - fl_lum * np.float32(0.10), 0.56, 0.80)
    metal[y_hw:y_mid, x_mid + t:] = np.float32(0.0)
    ao[y_hw:y_mid, x_mid + t:] = np.clip(np.float32(0.56) + fl_lum * np.float32(0.44), 0.44, 1.0)
    height[y_hw:y_mid, x_mid + t:] = fl_lum * np.float32(0.42) + (fl_lum - fl_blur) * np.float32(0.65)

    # 5. Bottom 512 px hardware/ceramic/glass strip
    def put_hw(x0, x1, ta, tr, tm, tao, th):
        alb[:y_hw, x0:x1] = ta
        rough[:y_hw, x0:x1] = tr
        metal[:y_hw, x0:x1] = tm
        ao[:y_hw, x0:x1] = tao
        height[:y_hw, x0:x1] = th

    # [0.00..0.25]: Gleaming brass tabletop perimeter rim & A-frame hinges (`metallic = 0.88`)
    put_hw(0, t, *synth_brushed_metal_tile(y_hw, t, base_hex='#cfa252', rough_mid=0.22, metal_val=0.88, seed=7711))
    # [0.25..0.50]: Sand-cast iron pedestal base & scroll feet
    put_hw(t, 2 * t, *synth_dark_iron_tile(y_hw, t, base_hex='#27292c', rough_mid=0.46, metal_val=0.82, seed=7712))
    # [0.50..0.625]: Glazed white porcelain espresso cups & saucers
    x_cr = 2 * t + t // 2
    p_alb = np.broadcast_to(lin_hex('#ede9e1')[None, None, :], (y_hw, x_cr - 2 * t, 3)).copy()
    put_hw(2 * t, x_cr, p_alb, np.full((y_hw, x_cr - 2 * t), 0.16, dtype=np.float32),
           np.zeros((y_hw, x_cr - 2 * t), dtype=np.float32), np.ones((y_hw, x_cr - 2 * t), dtype=np.float32),
           np.zeros((y_hw, x_cr - 2 * t), dtype=np.float32))
    # [0.625..0.750]: Rich dark espresso crema
    e_alb = np.broadcast_to(lin_hex('#4d2a14')[None, None, :], (y_hw, 3 * t - x_cr, 3)).copy()
    put_hw(x_cr, 3 * t, e_alb, np.full((y_hw, 3 * t - x_cr), 0.22, dtype=np.float32),
           np.zeros((y_hw, 3 * t - x_cr), dtype=np.float32), np.ones((y_hw, 3 * t - x_cr), dtype=np.float32),
           np.zeros((y_hw, 3 * t - x_cr), dtype=np.float32))
    # [0.75..1.00]: Clear low-iron architectural glass flower vase (`rough = 0.08`)
    v_alb = np.broadcast_to(lin_hex('#8aa8a8')[None, None, :], (y_hw, W - 3 * t, 3)).copy()
    put_hw(3 * t, W, v_alb, np.full((y_hw, W - 3 * t), 0.08, dtype=np.float32),
           np.zeros((y_hw, W - 3 * t), dtype=np.float32), np.ones((y_hw, W - 3 * t), dtype=np.float32),
           np.zeros((y_hw, W - 3 * t), dtype=np.float32))

    nrm = scharr_normal(height, strength=4.2)
    return alb, rough, metal, ao, nrm


# ============================================================================ Explicit UV0 Smooth Mesh Kit

class UvMesh:
    """Collector of 3D vertices, faces, explicit per-loop UV0 coordinates, and semantic material names
    in glTF Y-up space (metres, front = -Z, right of -Z viewer = -X, left of -Z viewer = +X)."""

    def __init__(self):
        self.v = []      # list[Vector]
        self.f = []      # list[tuple[int, ...]]
        self.uvs = []    # list[tuple[tuple[float, float], ...]] matching self.f
        self.mats = []   # list[str] semantic material name per face

    def vert(self, pt):
        i = len(self.v)
        self.v.append(Vector(pt))
        return i

    def face(self, idx, uvs, mat):
        assert len(idx) == len(uvs) and len(idx) >= 3
        if len(set(idx)) == len(idx):
            self.f.append(tuple(idx))
            self.uvs.append(tuple((float(u), float(v)) for (u, v) in uvs))
            self.mats.append(mat)

    def mark(self):
        return len(self.v), len(self.f)

    def apply(self, mk, xform):
        for i in range(mk[0], len(self.v)):
            self.v[i] = xform @ self.v[i]

    def place(self, mk, at=(0, 0, 0), axis=None, q=None, scale=None):
        mat = Matrix.Identity(4)
        if scale is not None:
            mat = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        if axis is not None:
            d = Vector(axis).normalized()
            u = Vector((0, 1, 0))
            rot = Quaternion((1, 0, 0), math.pi) if d.dot(u) < -0.99999 else u.rotation_difference(d)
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
        self.uvs[fi] = tuple(reversed(self.uvs[fi]))

    def orient_cap(self, fi, outward):
        if self.newell(self.f[fi]).dot(Vector(outward)) < 0:
            self.reverse(fi)

    def orient_from(self, f0, centre):
        c = Vector(centre)
        for fi in range(f0, len(self.f)):
            if self.newell(self.f[fi]).dot(self.centroid(self.f[fi]) - c) < 0:
                self.reverse(fi)


def _pad_rect(r, pad=0.004):
    u0, v0, u1, v1 = r
    du, dv = (u1 - u0) * pad, (v1 - v0) * pad
    return (u0 + du, v0 + dv, u1 - du, v1 - dv)


def quad_uv(m, p0, p1, p2, p3, uv_rect, mat, outward=None):
    """Add quad with UV mapping p0=(u0,v0) BL, p1=(u1,v0) BR, p2=(u1,v1) TR, p3=(u0,v1) TL."""
    u0, v0, u1, v1 = uv_rect
    ids = [m.vert(p) for p in (p0, p1, p2, p3)]
    uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    m.face(ids, uvs, mat)
    if outward is not None:
        m.orient_cap(len(m.f) - 1, outward)


def front_sign_quad(m, x_lo, x_hi, y_lo, y_hi, z, uv_rect, mat, face_front_neg_z=True):
    """Vertical readable sign quad guaranteed right-side-up and unmirrored!
    - When `face_front_neg_z=True` (normal -Z): viewer stands at -Z looking +Z ->
      viewer's LEFT is +X (`x_hi`), viewer's RIGHT is -X (`x_lo`).
    - When `face_front_neg_z=False` (normal +Z): viewer stands at +Z looking -Z ->
      viewer's LEFT is -X (`x_lo`), viewer's RIGHT is +X (`x_hi`).
    """
    if face_front_neg_z:
        quad_uv(
            m,
            (x_hi, y_lo, z), (x_lo, y_lo, z), (x_lo, y_hi, z), (x_hi, y_hi, z),
            uv_rect, mat, outward=(0, 0, -1),
        )
    else:
        quad_uv(
            m,
            (x_lo, y_lo, z), (x_hi, y_lo, z), (x_hi, y_hi, z), (x_lo, y_hi, z),
            uv_rect, mat, outward=(0, 0, 1),
        )


def box_uv(m, mn, mx, uv_rect, mat, q=None, pivot=None, pad=0.01):
    """6-face cuboid with clean non-degenerate UVs mapped inside uv_rect."""
    mn, mx = Vector(mn), Vector(mx)
    c = (mn + mx) * 0.5
    u0, v0, u1, v1 = _pad_rect(uv_rect, pad)
    mk = m.mark()
    # 6 outward faces with clean planar UVs
    faces = [
        # -Z front (left=+X, right=-X)
        ([(mx.x, mn.y, mn.z), (mn.x, mn.y, mn.z), (mn.x, mx.y, mn.z), (mx.x, mx.y, mn.z)], (0, 0, -1)),
        # +Z back (left=-X, right=+X)
        ([(mn.x, mn.y, mx.z), (mx.x, mn.y, mx.z), (mx.x, mx.y, mx.z), (mn.x, mx.y, mx.z)], (0, 0, 1)),
        # +X right-of-origin (left=+Z, right=-Z)
        ([(mx.x, mn.y, mx.z), (mx.x, mn.y, mn.z), (mx.x, mx.y, mn.z), (mx.x, mx.y, mx.z)], (1, 0, 0)),
        # -X left-of-origin (left=-Z, right=+Z)
        ([(mn.x, mn.y, mn.z), (mn.x, mn.y, mx.z), (mn.x, mx.y, mx.z), (mn.x, mx.y, mn.z)], (-1, 0, 0)),
        # +Y top
        ([(mn.x, mx.y, mx.z), (mx.x, mx.y, mx.z), (mx.x, mx.y, mn.z), (mn.x, mx.y, mn.z)], (0, 1, 0)),
        # -Y bottom
        ([(mn.x, mn.y, mn.z), (mx.x, mn.y, mn.z), (mx.x, mn.y, mx.z), (mn.x, mn.y, mx.z)], (0, -1, 0)),
    ]
    for pts, nrm in faces:
        quad_uv(m, pts[0], pts[1], pts[2], pts[3], (u0, v0, u1, v1), mat, outward=nrm)
    if q is not None:
        pv = Vector(pivot) if pivot is not None else c
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))
    return mk


def cube_uv(m, c, size, uv_rect, mat, q=None, pad=0.01):
    c, size = Vector(c), Vector(size)
    return box_uv(m, c - size * 0.5, c + size * 0.5, uv_rect, mat, q=q, pivot=c, pad=pad)


def bar_uv(m, p0, p1, w, t, uv_rect, mat):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    mk = m.mark()
    box_uv(m, (-w * 0.5, 0.0, -t * 0.5), (w * 0.5, L, t * 0.5), uv_rect, mat)
    dn = d / L
    u = Vector((0, 1, 0))
    q = Quaternion((1, 0, 0), math.pi) if dn.dot(u) < -0.99999 else u.rotation_difference(dn)
    m.place(mk, at=p0, q=q)


def lathe_uv(m, prof, sides, uv_rect, mat, at=(0, 0, 0), axis=None, shape=None, phase=0.0, caps=(True, True), q=None, pad=0.01):
    """Smooth revolved surface with clean non-degenerate cylindrical UVs inside uv_rect."""
    u0, v0, u1, v1 = _pad_rect(uv_rect, pad)
    mk = m.mark()
    # Cumulative arc length along profile for V coordinate
    lens = [0.0]
    for k in range(1, len(prof)):
        dr = prof[k][0] - prof[k - 1][0]
        dy = prof[k][1] - prof[k - 1][1]
        lens.append(lens[-1] + math.hypot(dr, dy))
    tot_l = max(lens[-1], 1e-6)
    v_coords = [v0 + (v1 - v0) * (l / tot_l) for l in lens]

    rings = []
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

    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        va, vb = v_coords[k], v_coords[k + 1]
        for s in range(sides):
            ns = (s + 1) % sides
            ua = u0 + (u1 - u0) * (s / sides)
            ub = u0 + (u1 - u0) * ((s + 1) / sides)
            pts = [a[s], a[ns], b[ns], b[s]]
            uvs = [(ua, va), (ub, va), (ub, vb), (ua, vb)]
            # Collapse pole triangles cleanly
            uniq_idx, uniq_uv = [], []
            for pi, ui in zip(pts, uvs):
                if pi not in uniq_idx:
                    uniq_idx.append(pi)
                    uniq_uv.append(ui)
            if len(uniq_idx) >= 3:
                m.face(uniq_idx, uniq_uv, mat)

    # Orient side faces outward from Y axis
    score = 0.0
    for fi in range(f0, len(m.f)):
        nrm = m.newell(m.f[fi])
        c = m.centroid(m.f[fi])
        rvec = Vector((c.x, 0.0, c.z))
        if nrm.length > 1e-12 and rvec.length > 1e-9:
            score += nrm.normalized().dot(rvec.normalized()) * nrm.length
    if score < 0:
        for fi in range(f0, len(m.f)):
            m.reverse(fi)

    # Planar disk caps with non-degenerate circular UVs
    uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ru, rv = 0.45 * (u1 - u0), 0.45 * (v1 - v0)
    if caps[0] and prof[0][0] > 1e-7:
        cap_uv = [(uc + ru * math.cos(phase + TAU * s / sides), vc + rv * math.sin(phase + TAU * s / sides)) for s in range(sides)]
        m.face(list(rings[0]), cap_uv, mat)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if caps[1] and prof[-1][0] > 1e-7:
        cap_uv = [(uc + ru * math.cos(phase + TAU * s / sides), vc + rv * math.sin(phase + TAU * s / sides)) for s in range(sides)]
        m.face(list(rings[-1]), cap_uv, mat)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))

    m.place(mk, at=at, axis=axis, q=q)
    return mk


def sweep_uv(m, pts, radii, sides, uv_rect, mat, caps=True, phase=0.0, pad=0.01):
    """Smooth swept tube with clean tubular UVs inside uv_rect."""
    u0, v0, u1, v1 = _pad_rect(uv_rect, pad)
    pts = [Vector(p) for p in pts]
    n = len(pts)
    rad = lambda i: radii[min(i, len(radii) - 1)]

    def tan(i):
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
            d = nrm * math.cos(a) + b * math.sin(a)
            ring.append(m.vert(pts[i] + d * rad(i)))
        rings.append(ring)
        centres.append(pts[i])

    f0 = len(m.f)
    for k in range(n - 1):
        a, b = rings[k], rings[k + 1]
        va = v0 + (v1 - v0) * (k / max(n - 1, 1))
        vb = v0 + (v1 - v0) * ((k + 1) / max(n - 1, 1))
        for s in range(sides):
            ns = (s + 1) % sides
            ua = u0 + (u1 - u0) * (s / sides)
            ub = u0 + (u1 - u0) * ((s + 1) / sides)
            m.face([a[s], a[ns], b[ns], b[s]], [(ua, va), (ub, va), (ub, vb), (ua, vb)], mat)
    score = 0.0
    for fi in range(f0, len(m.f)):
        nm = m.newell(m.f[fi])
        c = m.centroid(m.f[fi])
        k = min(range(n), key=lambda kk: (centres[kk] - c).length)
        r = c - centres[k]
        if nm.length > 1e-12 and r.length > 1e-9:
            score += nm.normalized().dot(r.normalized()) * nm.length
    if score < 0:
        for fi in range(f0, len(m.f)):
            m.reverse(fi)
    if caps:
        uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        ru, rv = 0.4 * (u1 - u0), 0.4 * (v1 - v0)
        cuv = [(uc + ru * math.cos(TAU * s / sides), vc + rv * math.sin(TAU * s / sides)) for s in range(sides)]
        m.face(list(rings[0]), cuv, mat)
        m.orient_cap(len(m.f) - 1, -tan(0))
        m.face(list(rings[-1]), cuv, mat)
        m.orient_cap(len(m.f) - 1, tan(n - 1))


def bez(p, k):
    p = [Vector(x) for x in p]
    out = []
    for i in range(k + 1):
        t = i / k
        u = 1.0 - t
        out.append(p[0] * (u * u * u) + p[1] * (3 * u * u * t) + p[2] * (3 * u * t * t) + p[3] * (t * t * t))
    return out


def superellipse(p):
    return lambda a: (abs(math.cos(a)) ** p + abs(math.sin(a)) ** p) ** (-1.0 / p)


# ============================================================================ 1. ferryGreatSeal (<= 2,200 tris)

def build_ferry_great_seal(m):
    """5.55 m diameter circular 1898 State of California Great Seal Venetian marble terrazzo mosaic
    medallion with subtle 1.4 cm beveled architectural cast-bronze rim.
    UV orientation: looking toward local -Z (top of medallion = -Z, right = +X, left = -X, bottom = +Z)
    so when placed at `yaw = ferry_facade_yaw() + FRAC_PI_2` (`-Z -> +u` South, `+X -> +n` West),
    "THE GREAT SEAL OF THE STATE OF CALIFORNIA" reads right-side-up looking south (+u) from interior4/interior5!
    """
    sides = 72
    r_outer = 2.775   # 5.55 m diameter
    r_mosaic = 2.715  # 6 cm cast-bronze beveled outer collar ring
    uv_mosaic_r = 0.453  # exact outer dark Greek-key border radius in ca_great_seal_mosaic_albedo.jpg

    # 1. Silky 72-sided circular mosaic medallion top (3 concentric rings for smooth reflections)
    radii = [0.95, 1.85, r_mosaic]
    center_v = m.vert((0.0, 0.011, 0.0))
    rings = []
    for rr in radii:
        ring = []
        for s in range(sides):
            a = TAU * s / sides
            x = rr * math.cos(a)
            z = rr * math.sin(a)
            ring.append((m.vert((x, 0.011, z)), x, z))
        rings.append(ring)

    def seal_uv(x, z):
        # Local +X -> +u (right), Local -Z -> +v (top in Blender UV -> glTF top!)
        u = 0.5 + (x / r_mosaic) * uv_mosaic_r
        v = 0.5 + (-z / r_mosaic) * uv_mosaic_r
        return (u, v)

    # Inner fan
    r0 = rings[0]
    for s in range(sides):
        ns = (s + 1) % sides
        v0, x0, z0 = r0[s]
        v1, x1, z1 = r0[ns]
        m.face([center_v, v1, v0], [(0.5, 0.5), seal_uv(x1, z1), seal_uv(x0, z0)], 'seal_marble_mosaic:stone')
        m.orient_cap(len(m.f) - 1, (0, 1, 0))

    # Outer mosaic rings
    for k in range(len(rings) - 1):
        ra, rb = rings[k], rings[k + 1]
        for s in range(sides):
            ns = (s + 1) % sides
            a0, ax0, az0 = ra[s]
            a1, ax1, az1 = ra[ns]
            b1, bx1, bz1 = rb[ns]
            b0, bx0, bz0 = rb[s]
            m.face([a0, b0, b1, a1], [seal_uv(ax0, az0), seal_uv(bx0, bz0), seal_uv(bx1, bz1), seal_uv(ax1, az1)], 'seal_marble_mosaic:stone')
            m.orient_cap(len(m.f) - 1, (0, 1, 0))

    # 2. Subtle beveled 1.4 cm architectural cast-bronze framing ring (mapped cleanly into bronze corner strip!)
    # Corner zone r > 0.468: e.g. u in [0.015..0.14], v in [0.015..0.14] is 100% pure brushed bronze!
    bronze_uv = (0.015, 0.015, 0.140, 0.140)
    rim_prof = [
        (r_outer, 0.000),
        (r_outer, 0.009),
        (r_outer - 0.014, 0.014),
        (r_mosaic + 0.012, 0.014),
        (r_mosaic, 0.011),
    ]
    lathe_uv(m, rim_prof, sides, bronze_uv, 'seal_bronze_rim:bronze', caps=(False, False), pad=0.02)

    return {
        'front': '-Z (top of seal / +u South when yaw = ferry_facade_yaw + pi/2)',
        'outerDiameterM': 5.55,
        'thicknessM': 0.014,
    }


# ============================================================================ 2. ferryDeparturesSign (<= 1,800 tris)

def build_ferry_departures_sign(m):
    """4.80 m W x 0.24 m D x 1.25 m H double-sided hanging dark-bronze amber-LED
    `FERRY DEPARTURES - GATES B C E F G` board suspended from 1F ceiling (4.90 m).
    Origin y = 0.0 at bottom of sign cabinet -> world y = base_y + 3.65 .. 4.90 m.
    """
    # Atlas regions (6 unique SF Bay Ferry rows with ZERO duplicate rows!):
    # Header plaque inside v in [0.72..1.00]:
    uv_hdr = (0.036, 0.742, 0.964, 0.976)
    # Left 3 rows (`SAUSALITO 12:15`, `VALLEJO 12:30`, `OAKLAND 12:40`): v in [0.430..0.720]
    uv_led_left = (0.038, 0.430, 0.962, 0.720)
    # Right 3 rows (`TIBURON 12:45`, `ALAMEDA 12:50`, `LARKSPUR 13:00`): v in [0.140..0.430]
    uv_led_right = (0.038, 0.140, 0.962, 0.430)
    uv_bronze = (0.02, 0.02, 0.48, 0.12)
    uv_steel = (0.52, 0.02, 0.98, 0.12)

    # 1. Tall prominent beveled dark-bronze signboard cabinet (x in [-2.40, +2.40], y in [-0.34, +1.02],
    #    extending downward so the board reads bold and tall like Real Vlog #11 while hanger rods STILL stop
    #    strictly at `y = 1.25 m` -> world `4.92 m = Y_CEIL_1F`, 28 cm BELOW the 2F mosaic floor — ZERO poke-through!).
    box_uv(m, (-2.34, -0.30, -0.095), (2.34, 0.98, 0.095), uv_bronze, 'departures_bronze_frame:bronze')
    # Molded top cornice & bottom sill rails extending full 4.80 m W x 0.24 m D
    box_uv(m, (-2.40, 0.96, -0.120), (2.40, 1.02, 0.120), uv_bronze, 'departures_bronze_frame:bronze')
    box_uv(m, (-2.37, 0.92, -0.108), (2.37, 0.96, 0.108), uv_bronze, 'departures_bronze_frame:bronze')
    box_uv(m, (-2.40, -0.34, -0.120), (2.40, -0.29, 0.120), uv_bronze, 'departures_bronze_frame:bronze')
    # Mid divider horizontal transom bar separating header from LED screens (`y = 0.56..0.60`)
    box_uv(m, (-2.38, 0.560, -0.114), (2.38, 0.600, 0.114), uv_bronze, 'departures_bronze_frame:bronze')
    # Outer vertical architectural pilasters framing left/right end caps + center divider strictly below header!
    for (x0, x1) in [(-2.40, -2.26), (2.26, 2.40)]:
        box_uv(m, (x0, -0.30, -0.112), (x1, 0.97, 0.112), uv_bronze, 'departures_bronze_frame:bronze')
    box_uv(m, (-0.07, -0.30, -0.112), (0.07, 0.565, 0.112), uv_bronze, 'departures_bronze_frame:bronze')

    # Decorative cast-bronze corner rivet bosses on both faces (never blocking header!)
    for sz in (-1.0, 1.0):
        for rx in (-2.33, 2.33):
            for ry in (-0.22, 0.580, 0.90):
                lathe_uv(
                    m, [(0.016, 0.0), (0.016, 0.007), (0.009, 0.012)], 6, uv_bronze,
                    'departures_bronze_frame:bronze', at=(rx, ry, sz * 0.112), axis=(0, 0, sz), caps=(False, True),
                )

    # 2. Double-sided BOLD luminous `FERRY DEPARTURES   1:29` header & tall twin amber-LED schedule displays!
    for face_neg_z in (True, False):
        zf_hdr = -0.104 if face_neg_z else 0.104
        zf_led = -0.100 if face_neg_z else 0.100
        # Full-width luminous matte `FERRY DEPARTURES  1:29` header (`4.44 m W x 0.34 m H`, 100% readable!)
        front_sign_quad(m, -2.22, 2.22, 0.605, 0.945, zf_hdr, uv_hdr, 'departures_led_glass:emissive-glass', face_front_neg_z=face_neg_z)
        # Tall twin amber-LED schedule displays (`y = -0.28..+0.55`, height = 0.83 m!)
        if face_neg_z:
            # Facing -Z: viewer's left is +X, viewer's right is -X
            front_sign_quad(m, 0.10, 2.22, -0.280, 0.550, zf_led, uv_led_left, 'departures_led_glass:emissive-glass', face_front_neg_z=True)
            front_sign_quad(m, -2.22, -0.10, -0.280, 0.550, zf_led, uv_led_right, 'departures_led_glass:emissive-glass', face_front_neg_z=True)
        else:
            # Facing +Z: viewer's left is -X, viewer's right is +X
            front_sign_quad(m, -2.22, -0.10, -0.280, 0.550, zf_led, uv_led_left, 'departures_led_glass:emissive-glass', face_front_neg_z=False)
            front_sign_quad(m, 0.10, 2.22, -0.280, 0.550, zf_led, uv_led_right, 'departures_led_glass:emissive-glass', face_front_neg_z=False)

    # 3. Twin gunmetal-steel vertical suspension rods, clevis collars & ceiling escutcheon plates (`y = 1.02..1.25 m`,
    #    seating flush at exact `Y_CEIL_1F = 4.92 m`, strictly 28 cm below the 2F mosaic floor!)
    for sx in (-1.65, 1.65):
        rod_prof = [
            (0.055, 1.015), (0.055, 1.045), (0.026, 1.060),
            (0.022, 1.070), (0.022, 1.222),
            (0.068, 1.228), (0.068, 1.250),
        ]
        lathe_uv(m, rod_prof, 10, uv_steel, 'departures_hanger_steel:iron', at=(sx, 0.0, 0.0), caps=(True, True))

    return {
        'front': '-Z (faces West +n into Central Crossing at yaw = ferry_facade_yaw)',
        'doubleSided': True,
        'widthM': 4.80,
        'depthM': 0.24,
        'heightM': 1.59,
    }


# ============================================================================ 3. ferryBronzePlaque (<= 900 tris)

def build_ferry_bronze_plaque(m):
    """1.15 m W x 0.10 m D x 0.85 m H ornate 1898 cast-bronze historic plaque with verdigris patina
    & carved Beaux-Arts Colusa sandstone rosette/dentil plinth surround. Front faces -Z."""
    uv_plaque = (0.008, 0.508, 0.492, 0.992)
    uv_bronze_rim = (0.52, 0.52, 0.98, 0.98)
    uv_frieze = (0.01, 0.01, 0.49, 0.49)
    uv_dentil = (0.01, 0.14, 0.49, 0.26)
    uv_ashlar = (0.52, 0.02, 0.98, 0.48)

    # 1. Stepped carved Colusa sandstone plinth base (`y = 0.00..0.16 m`, full 1.15 m W x 0.10 m D)
    box_uv(m, (-0.575, 0.000, -0.050), (0.575, 0.070, 0.050), uv_ashlar, 'plaque_sandstone_plinth:stone')
    box_uv(m, (-0.545, 0.070, -0.044), (0.545, 0.130, 0.044), uv_ashlar, 'plaque_sandstone_plinth:stone')
    # Carved dentil frieze band across plinth front (`y = 0.072..0.128 m`)
    front_sign_quad(m, -0.535, 0.535, 0.072, 0.128, -0.045, uv_dentil, 'plaque_sandstone_plinth:stone', face_front_neg_z=True)

    # 2. Architectural Colusa sandstone carved tablet surround (`y = 0.130..0.790 m`)
    box_uv(m, (-0.515, 0.130, -0.036), (0.515, 0.790, 0.050), uv_ashlar, 'plaque_sandstone_plinth:stone')
    # Flanking carved Beaux-Arts sandstone rosette side pilasters (`x in [-0.515..-0.325]` and `[+0.325..+0.515]`)
    uv_ros = (0.14, 0.25, 0.36, 0.47)
    for (x0, x1) in [(-0.505, -0.335), (0.335, 0.505)]:
        box_uv(m, (x0, 0.145, -0.044), (x1, 0.775, -0.030), uv_ashlar, 'plaque_sandstone_plinth:stone')
        # Upper & lower carved sandstone rosette medallions on each flanking pilaster
        front_sign_quad(m, x0 + 0.008, x1 - 0.008, 0.510, 0.680, -0.045, uv_ros, 'plaque_sandstone_plinth:stone', face_front_neg_z=True)
        front_sign_quad(m, x0 + 0.008, x1 - 0.008, 0.240, 0.410, -0.045, uv_ros, 'plaque_sandstone_plinth:stone', face_front_neg_z=True)

    # 3. Crowned sandstone dentil cornice cap (`y = 0.790..0.850 m`, width 1.15 m)
    box_uv(m, (-0.545, 0.790, -0.044), (0.545, 0.818, 0.046), uv_ashlar, 'plaque_sandstone_plinth:stone')
    box_uv(m, (-0.575, 0.818, -0.050), (0.575, 0.850, 0.050), uv_ashlar, 'plaque_sandstone_plinth:stone')
    front_sign_quad(m, -0.535, 0.535, 0.791, 0.817, -0.045, uv_dentil, 'plaque_sandstone_plinth:stone', face_front_neg_z=True)

    # 4. Ornate beveled 1898 cast-bronze historic dedication plaque (`0.62 m W x 0.60 m H` -> exact 1:1 proportion!)
    # Beveled bronze slab projecting crisply out to `z = -0.049 m`
    px0, px1 = -0.310, 0.310
    py0, py1 = 0.160, 0.760
    zb_back = -0.035
    zb_front = -0.049
    bev = 0.014
    # Front readable cast-bronze plaque face (`SAN FRANCISCO FERRY BUILDING • ARCHITECT A. PAGE BROWN • EST. 1898`)
    front_sign_quad(m, px0 + bev, px1 - bev, py0 + bev, py1 - bev, zb_front, uv_plaque, 'plaque_cast_bronze:bronze', face_front_neg_z=True)
    # 4 smooth chamfered bronze bevel edges connecting outer rim to plaque face
    quad_uv(m, (px1, py0, zb_back), (px0, py0, zb_back), (px0 + bev, py0 + bev, zb_front), (px1 - bev, py0 + bev, zb_front), uv_bronze_rim, 'plaque_cast_bronze:bronze', outward=(0, -1, -1))
    quad_uv(m, (px0, py1, zb_back), (px1, py1, zb_back), (px1 - bev, py1 - bev, zb_front), (px0 + bev, py1 - bev, zb_front), uv_bronze_rim, 'plaque_cast_bronze:bronze', outward=(0, 1, -1))
    quad_uv(m, (px1, py1, zb_back), (px1, py0, zb_back), (px1 - bev, py0 + bev, zb_front), (px1 - bev, py1 - bev, zb_front), uv_bronze_rim, 'plaque_cast_bronze:bronze', outward=(1, 0, -1))
    quad_uv(m, (px0, py0, zb_back), (px0, py1, zb_back), (px0 + bev, py1 - bev, zb_front), (px0 + bev, py0 + bev, zb_front), uv_bronze_rim, 'plaque_cast_bronze:bronze', outward=(-1, 0, -1))

    # 4 domed bronze rosette corner mounting bolts aligned directly over the 4 plaque corner bosses!
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            lathe_uv(
                m, [(0.015, 0.0), (0.015, 0.005), (0.008, 0.010), (0.0, 0.012)], 8, uv_bronze_rim,
                'plaque_cast_bronze:bronze', at=(sx * 0.228, 0.460 + sy * 0.224, zb_front + 0.001),
                axis=(0, 0, -1), caps=(False, False),
            )

    return {
        'front': '-Z (faces West +n toward Harry Bridges Plaza at yaw = ferry_facade_yaw)',
        'widthM': 1.15,
        'depthM': 0.10,
        'heightM': 0.85,
    }


# ============================================================================ 4. ferryMarketStall (<= 5,500 tris)

def build_ferry_market_stall(m):
    """3.80 m W x 1.35 m D x 2.65 m H artisan marketplace stall hero asset for 1F Great Nave alcoves.
    Strictly bounded x in [-1.90, +1.90], z in [-0.675, +0.675], y in [0.00, 2.65]. Front faces -Z."""
    # Atlas UV rects
    uv_cb_left  = (0.004, 0.754, 0.123, 0.996)   # ARTISAN SOURDOUGH chalkboard
    uv_cb_right = (0.127, 0.754, 0.246, 0.996)   # PACIFIC RAW BAR chalkboard
    uv_blade_tl = (0.258, 0.880, 0.371, 0.992)   # EMBARCADERO BAKERY
    uv_blade_tr = (0.379, 0.880, 0.492, 0.992)   # HARBOR COFFEE ROASTERS
    uv_blade_bl = (0.258, 0.758, 0.371, 0.870)   # BAYVIEW OYSTER BAR
    uv_blade_br = (0.379, 0.758, 0.492, 0.870)   # MARIN ARTISAN CHEESE
    uv_subway   = (0.504, 0.754, 0.746, 0.996)   # Emerald & cream subway tile + brass bar
    uv_gate     = (0.754, 0.754, 0.996, 0.996)   # Riveted perforated folding steel gate
    uv_bread    = (0.004, 0.504, 0.246, 0.746)   # Sourdough, braids, croissants in wicker baskets
    uv_bread_tl = (0.006, 0.628, 0.122, 0.744)
    uv_bread_tr = (0.128, 0.628, 0.244, 0.744)
    uv_bread_br = (0.128, 0.506, 0.244, 0.622)
    uv_flowers  = (0.254, 0.504, 0.496, 0.746)   # Dahlias, sunflowers, hydrangeas
    uv_cheese   = (0.504, 0.504, 0.746, 0.746)   # Cheese wheels & racked wine bottles on honey-oak
    uv_walnut   = (0.756, 0.506, 0.994, 0.744)   # Dark oiled walnut cabinetry
    uv_marble   = (0.006, 0.006, 0.244, 0.494)   # Veined Carrara marble counter slab
    uv_chrome   = (0.256, 0.006, 0.494, 0.494)   # Brushed chrome / stainless espresso machine
    uv_brass    = (0.506, 0.006, 0.744, 0.494)   # Brushed brass trim, footrail & vitrine mullions
    uv_glass_top = (0.756, 0.260, 0.994, 0.494)  # Smoked tempered vitrine glass
    uv_bottle    = (0.756, 0.006, 0.994, 0.240)  # Deep Bordeaux bottle glass

    # 1. Walnut & Carrara Marble Main Front Counter (`x in [-1.62, +1.62], z in [-0.60, +0.04], y in [0.00, 0.96]`)
    # Dark recessed toe-kick base
    box_uv(m, (-1.58, 0.00, -0.52), (1.58, 0.09, 0.02), uv_walnut, 'stall_walnut_oak:wood')
    # Main walnut counter body
    box_uv(m, (-1.60, 0.09, -0.58), (1.60, 0.90, 0.04), uv_walnut, 'stall_walnut_oak:wood')
    # 5 raised walnut vertical shaker pilasters + inset horizontal top/bottom rails (offset 3 mm so zero coplanar overlap!)
    for px in (-1.56, -0.78, 0.00, 0.78, 1.56):
        box_uv(m, (px - 0.045, 0.10, -0.606), (px + 0.045, 0.89, -0.576), uv_walnut, 'stall_walnut_oak:wood')
    for (rx0, rx1) in [(-1.515, -0.825), (-0.735, -0.045), (0.045, 0.735), (0.825, 1.515)]:
        box_uv(m, (rx0, 0.10, -0.602), (rx1, 0.16, -0.576), uv_walnut, 'stall_walnut_oak:wood')
        box_uv(m, (rx0, 0.83, -0.602), (rx1, 0.89, -0.576), uv_walnut, 'stall_walnut_oak:wood')
    # Brushed-brass customer footrail bar along front (`z = -0.65`, strictly inside `±0.675 m`!)
    lathe_uv(m, [(0.018, -1.52), (0.018, 1.52)], 8, uv_brass, 'stall_brass_chrome:metal', at=(0.0, 0.17, -0.650), axis=(1, 0, 0))
    for fx in (-1.35, -0.45, 0.45, 1.35):
        bar_uv(m, (fx, 0.17, -0.650), (fx, 0.17, -0.575), 0.020, 0.020, uv_brass, 'stall_brass_chrome:metal')
        bar_uv(m, (fx, 0.00, -0.650), (fx, 0.17, -0.650), 0.020, 0.020, uv_brass, 'stall_brass_chrome:metal')
    # Thick honed Carrara marble countertop slab (`y = 0.90..0.96 m`, bullnose stepped lip)
    box_uv(m, (-1.64, 0.900, -0.625), (1.64, 0.946, 0.065), uv_marble, 'stall_marble_tile:stone')
    box_uv(m, (-1.63, 0.946, -0.615), (1.63, 0.960, 0.055), uv_marble, 'stall_marble_tile:stone')

    # 2. Crackle-Glazed Emerald & Cream Subway Tile Backsplash Wall + Back Credenza (`z = +0.52..+0.675 m`)
    box_uv(m, (-1.74, 0.00, 0.36), (1.74, 0.90, 0.675), uv_walnut, 'stall_walnut_oak:wood')
    box_uv(m, (-1.75, 0.90, 0.35), (1.75, 0.95, 0.675), uv_marble, 'stall_marble_tile:stone')
    # Solid structural rear wall backing
    box_uv(m, (-1.78, 0.94, 0.60), (1.78, 2.52, 0.675), uv_walnut, 'stall_walnut_oak:wood')
    # Full-width emerald & cream glazed subway tile backsplash in 2 crisp tiled 1.74 m x 1.56 m bays (1:1 aspect!)
    front_sign_quad(m, 0.00, 1.74, 0.95, 2.49, 0.596, uv_subway, 'stall_marble_tile:stone', face_front_neg_z=True)
    front_sign_quad(m, -1.74, 0.00, 0.95, 2.49, 0.596, uv_subway, 'stall_marble_tile:stone', face_front_neg_z=True)
    # Real 3D brushed-brass architectural trim rail across the subway tile backsplash
    box_uv(m, (-1.75, 1.62, 0.576), (1.75, 1.66, 0.600), uv_brass, 'stall_brass_chrome:metal')

    # 3. Recessed Honey-Oak Artisan Cheese Wheels & Racked Wine Bottles Display (`x in [-1.62, -0.34], y in [0.95, 2.15]`)
    box_uv(m, (-1.62, 0.95, 0.42), (-0.34, 2.15, 0.594), uv_walnut, 'stall_walnut_oak:wood')
    # Crisp 1:1 cheese & wine shelving hero back panel (`1.20 m W x 1.14 m H`)
    front_sign_quad(m, -1.58, -0.38, 0.98, 2.12, 0.418, uv_cheese, 'stall_walnut_oak:wood', face_front_neg_z=True)
    # 3D protruding honey-oak shelf ledges & sculpted cheese wheels + wine bottles in front of the alcove
    for sy in (0.96, 1.52, 2.12):
        box_uv(m, (-1.63, sy, 0.34), (-0.33, sy + 0.04, 0.46), uv_walnut, 'stall_walnut_oak:wood')
    for (cx, cy, r_ch, h_ch) in [(-1.38, 1.00, 0.11, 0.08), (-1.12, 1.00, 0.095, 0.07), (-1.34, 1.56, 0.10, 0.075)]:
        lathe_uv(m, [(r_ch, 0.0), (r_ch, h_ch)], 12, (0.52, 0.52, 0.62, 0.62), 'stall_artisan_goods:fabric', at=(cx, cy, 0.39))
    # 3 sculpted dark-emerald Bordeaux wine bottles standing on upper cheese/wine shelf
    for wx in (-0.72, -0.58, -0.45):
        btl = [(0.036, 0.0), (0.036, 0.18), (0.015, 0.23), (0.014, 0.29), (0.016, 0.30)]
        lathe_uv(m, btl, 8, uv_bottle, 'stall_vitrine_glass:clear-glass', at=(wx, 1.56, 0.39), caps=(False, True))

    # 4. Twin Walnut-Framed Chalkboard Menu Panels (`ARTISAN SOURDOUGH` & `PACIFIC RAW BAR`)
    # Placed at crisp eye level `y = 1.12..1.98 m` cleanly BELOW the hanging merchant blade signs (`y = 2.04..2.46 m`) -> ZERO overlap!
    for (x0, x1, uvc) in [(0.92, 1.56, uv_cb_left), (0.18, 0.82, uv_cb_right)]:
        box_uv(m, (x0 - 0.025, 1.10, 0.555), (x1 + 0.025, 2.00, 0.598), uv_walnut, 'stall_walnut_oak:wood')
        front_sign_quad(m, x0, x1, 1.12, 1.98, 0.553, uvc, 'stall_blade_enamel:painted-metal', face_front_neg_z=True)

    # 5. 2-Group Brushed-Chrome Commercial Espresso Machine (`x in [+0.86, +1.52], z in [-0.46, -0.04], y in [0.96, 1.46]`)
    # Base stainless drip-tray plinth & stepped La Marzocco style boiler housing
    box_uv(m, (0.86, 0.96, -0.46), (1.52, 1.03, -0.04), uv_chrome, 'stall_brass_chrome:metal')
    box_uv(m, (0.88, 1.03, -0.34), (1.50, 1.40, -0.05), uv_chrome, 'stall_brass_chrome:metal')
    box_uv(m, (0.86, 1.36, -0.42), (1.52, 1.43, -0.04), uv_chrome, 'stall_brass_chrome:metal')
    # Brass cup-warmer perimeter guard rail atop espresso machine (`y = 1.46`)
    for (p0, p1) in [((0.88, 1.46, -0.40), (1.50, 1.46, -0.40)), ((0.88, 1.46, -0.06), (1.50, 1.46, -0.06)),
                     ((0.88, 1.46, -0.40), (0.88, 1.46, -0.06)), ((1.50, 1.46, -0.40), (1.50, 1.46, -0.06))]:
        bar_uv(m, p0, p1, 0.012, 0.012, uv_brass, 'stall_brass_chrome:metal')
    # Twin cylindrical brew group heads + angled portafilter handles + curved steam wands
    for gx in (1.05, 1.33):
        lathe_uv(m, [(0.045, 0.0), (0.045, 0.09), (0.036, 0.11)], 10, uv_chrome, 'stall_brass_chrome:metal', at=(gx, 1.24, -0.39))
        bar_uv(m, (gx, 1.24, -0.39), (gx, 1.19, -0.52), 0.018, 0.018, uv_walnut, 'stall_walnut_oak:wood')
    for sx in (0.93, 1.45):
        wand = [(sx, 1.32, -0.36), (sx, 1.22, -0.43), (sx, 1.12, -0.45)]
        sweep_uv(m, wand, [0.008], 6, uv_chrome, 'stall_brass_chrome:metal')

    # 6. Glass & Brushed-Brass Pastry Vitrine + Golden Sourdough & Croissant Wicker Baskets (`x in [-0.46, +0.74]`)
    # Brushed-brass corner posts & upper frame mullions (`y = 0.96..1.50`)
    vx0, vx1 = -0.46, 0.74
    vz0, vz1 = -0.56, -0.06
    for px in (vx0, vx1):
        for pz in (vz0, vz1):
            box_uv(m, (px - 0.014, 0.96, pz - 0.014), (px + 0.014, 1.50, pz + 0.014), uv_brass, 'stall_brass_chrome:metal')
    box_uv(m, (vx0 - 0.015, 1.485, vz0 - 0.015), (vx1 + 0.015, 1.512, vz0 + 0.015), uv_brass, 'stall_brass_chrome:metal')
    box_uv(m, (vx0 - 0.015, 1.485, vz1 - 0.015), (vx1 + 0.015, 1.512, vz1 + 0.015), uv_brass, 'stall_brass_chrome:metal')
    box_uv(m, (vx0 - 0.015, 1.485, vz0), (vx0 + 0.015, 1.512, vz1), uv_brass, 'stall_brass_chrome:metal')
    box_uv(m, (vx1 - 0.015, 1.485, vz0), (vx1 + 0.015, 1.512, vz1), uv_brass, 'stall_brass_chrome:metal')
    # Tiered slanted walnut pastry display trays inside vitrine (`y = 0.98..1.28`)
    for (bx0, bx1, by, uvb) in [
        (0.18, 0.68, 1.00, uv_bread_tl),
        (-0.38, 0.12, 1.00, uv_bread_tr),
        (-0.34, 0.64, 1.24, uv_bread_br),
    ]:
        # Slanted woven wicker tray + 3D mounded bread/croissant surface facing viewer (-Z/+Y)!
        box_uv(m, (bx0, by, -0.48), (bx1, by + 0.055, -0.14), uv_walnut, 'stall_walnut_oak:wood')
        # Mounded 3D sourdough display top angled 22 deg toward shopper so golden loaves read crisply!
        y_f, y_b = by + 0.06, by + 0.16
        quad_uv(m, (bx1 - 0.02, y_f, -0.47), (bx0 + 0.02, y_f, -0.47), (bx0 + 0.02, y_b, -0.15), (bx1 - 0.02, y_b, -0.15), uvb, 'stall_artisan_goods:fabric', outward=(0, 1, -0.4))
    # Sleek smoked reflective tempered vitrine glass top & narrow upper sneeze-lip (`y = 1.44..1.50`) so sourdough & croissants shine unobstructed!
    box_uv(m, (vx0 + 0.015, 1.495, vz0 + 0.015), (vx1 - 0.015, 1.508, vz1 - 0.015), uv_glass_top, 'stall_vitrine_glass:clear-glass')
    box_uv(m, (vx0 + 0.015, 1.445, vz0 - 0.006), (vx1 - 0.015, 1.495, vz0 + 0.006), uv_glass_top, 'stall_vitrine_glass:clear-glass')

    # 7. Artisan California Flower Bouquet Display Crate (`x in [-1.54, -0.58], z in [-0.56, -0.06], y in [0.96, 1.48]`)
    # Honey-oak florist crate + 3 dark galvanized zinc florist buckets holding full ruffled California flower bouquets!
    box_uv(m, (-1.52, 0.96, -0.54), (-0.60, 1.12, -0.08), uv_walnut, 'stall_walnut_oak:wood')
    for (fx, fy, fz, fr, fh) in [
        (-1.32, 1.12, -0.32, 0.17, 0.30),
        (-1.06, 1.12, -0.27, 0.19, 0.35),
        (-0.80, 1.12, -0.33, 0.17, 0.29),
    ]:
        # Tapered zinc florist bucket rising out of crate
        lathe_uv(m, [(fr * 0.52, 0.0), (fr * 0.68, 0.14), (fr * 0.72, 0.15)], 10, uv_chrome, 'stall_brass_chrome:metal', at=(fx, fy, fz), caps=(False, True))
        # Tall organic ruffled floral bouquet cluster brimming out of bucket (smooth 20-sided profile!)
        prof = [
            (fr * 0.66, 0.12), (fr * 0.96, 0.12 + fh * 0.22), (fr * 1.10, 0.12 + fh * 0.46),
            (fr * 1.12, 0.12 + fh * 0.68), (fr * 0.92, 0.12 + fh * 0.84),
            (fr * 0.52, 0.12 + fh * 0.95), (0.0, 0.12 + fh),
        ]
        lathe_uv(
            m, prof, 20, uv_flowers, 'stall_artisan_goods:fabric',
            at=(fx, fy, fz),
            shape=lambda a: 1.0 + 0.11 * math.sin(4 * a) + 0.07 * math.cos(7 * a),
            caps=(False, False), pad=0.04,
        )

    # 8. Folded Riveted Perforated Gunmetal-Steel Lattice Gate Wings (`x in [-1.90..-1.66]` and `[+1.66..+1.90]`)
    # Strictly trimmed flush beneath the walnut cornice fascia roof (`y <= 2.50 m`) so ZERO posts protrude!
    for sx in (-1.0, 1.0):
        gx_out = sx * 1.88
        gx_in = sx * 1.66
        # Heavy steel jamb post + folded accordion gate leaf pair spanning `z = -0.64..+0.60, y = 0.00..2.50`
        box_uv(m, (min(gx_out, gx_out - sx * 0.05), 0.00, 0.54), (max(gx_out, gx_out - sx * 0.05), 2.50, 0.66), uv_gate, 'stall_lattice_gate:iron', pad=0.02)
        box_uv(m, (min(gx_out, gx_out - sx * 0.05), 0.00, -0.65), (max(gx_out, gx_out - sx * 0.05), 2.50, -0.57), uv_gate, 'stall_lattice_gate:iron', pad=0.02)
        # Perforated lattice wing panel running front-to-back along alcove side wall
        z_a, z_b = -0.58, 0.56
        x_mid = 0.5 * (gx_out + gx_in)
        # Inner & outer faces of the lattice gate wing
        for face_in in (True, False):
            xf = x_mid - sx * (0.018 if face_in else -0.018)
            out_n = (-sx, 0, 0) if face_in else (sx, 0, 0)
            quad_uv(m, (xf, 0.04, z_a), (xf, 0.04, z_b), (xf, 2.45, z_b), (xf, 2.45, z_a), uv_gate, 'stall_lattice_gate:iron', outward=out_n)
        # Top & bottom steel frame rails of the gate leaf
        box_uv(m, (x_mid - 0.022, 0.00, -0.60), (x_mid + 0.022, 0.06, 0.58), uv_gate, 'stall_lattice_gate:iron')
        box_uv(m, (x_mid - 0.022, 2.44, -0.60), (x_mid + 0.022, 2.50, 0.58), uv_gate, 'stall_lattice_gate:iron')

    # 9. Overhead Walnut & Dark-Bronze Fascia Header Beam (`y = 2.48..2.65 m`, full `3.80 m W`)
    box_uv(m, (-1.90, 2.50, -0.66), (1.90, 2.65, 0.675), uv_walnut, 'stall_walnut_oak:wood')
    box_uv(m, (-1.90, 2.47, -0.675), (1.90, 2.52, -0.58), uv_brass, 'stall_brass_chrome:metal')

    # 10. Double-Sided Hanging Enamel & Bronze Merchant Blade Signs (`y = 2.02..2.46 m`, `z = -0.54 m`)
    # Twin side-by-side square merchant plaques (`0.42 m x 0.42 m` each -> exact 1:1 natural proportion!)
    for (cx, u_front, u_back) in [
        (0.55, uv_blade_tl, uv_blade_bl),    # Left sign: EMBARCADERO BAKERY / BAYVIEW OYSTER BAR
        (-0.55, uv_blade_tr, uv_blade_br),   # Right sign: HARBOR COFFEE ROASTERS / MARIN ARTISAN CHEESE
    ]:
        box_uv(m, (cx - 0.225, 2.01, -0.562), (cx + 0.225, 2.45, -0.518), uv_brass, 'stall_brass_chrome:metal')
        front_sign_quad(m, cx - 0.205, cx + 0.205, 2.025, 2.435, -0.564, u_front, 'stall_blade_enamel:painted-metal', face_front_neg_z=True)
        front_sign_quad(m, cx - 0.205, cx + 0.205, 2.025, 2.435, -0.516, u_back, 'stall_blade_enamel:painted-metal', face_front_neg_z=False)
        for rx in (cx - 0.14, cx + 0.14):
            bar_uv(m, (rx, 2.45, -0.54), (rx, 2.52, -0.54), 0.012, 0.012, uv_brass, 'stall_brass_chrome:metal')

    return {
        'front': '-Z (faces into Great Nave concourse; z in [-0.675, +0.675] strictly clear of walkway)',
        'widthM': 3.80,
        'depthM': 1.35,
        'heightM': 2.65,
    }


# ============================================================================ 5. ferryBayPatio (<= 5,500 tris)

def _build_bay_bistro_table(m, tx, tz, yaw_deg, uv_bistro, uv_iron):
    mk = m.mark()
    sq = superellipse(4.6)
    top_prof = [(0.320, 0.706), (0.354, 0.712), (0.360, 0.724), (0.356, 0.738), (0.340, 0.742)]
    lathe_uv(m, top_prof, 16, uv_bistro, 'bay_patio_bistro_metal:painted-metal', shape=sq, caps=(True, True))
    lathe_uv(m, [(0.026, 0.220), (0.026, 0.708)], 8, uv_iron, 'bay_patio_iron_hardware:iron', caps=(True, False))
    for k in range(4):
        a = (k * 0.5 + 0.25) * math.pi
        ca, sa = math.cos(a), math.sin(a)
        pts = bez([(0.018 * ca, 0.255, 0.018 * sa), (0.050 * ca, 0.165, 0.050 * sa),
                   (0.240 * ca, 0.115, 0.240 * sa), (0.275 * ca, 0.006, 0.275 * sa)], 4)
        sweep_uv(m, pts, [0.013, 0.012, 0.012, 0.011, 0.011], 5, uv_iron, 'bay_patio_iron_hardware:iron', caps=True)
    m.place(mk, at=(tx, 0.0, tz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def _build_bay_bistro_chair(m, cx, cz, yaw_deg, uv_bistro, uv_iron):
    mk = m.mark()
    w = 0.195
    for sx in (-1.0, 1.0):
        rear = [(sx * (w + 0.012), 0.0, -0.22), (sx * w, 0.24, -0.185), (sx * w, 0.445, -0.170), (sx * w, 0.815, -0.235)]
        sweep_uv(m, rear, [0.010], 5, uv_iron, 'bay_patio_iron_hardware:iron', caps=True)
        front = [(sx * (w + 0.008), 0.0, 0.195), (sx * w, 0.23, 0.175), (sx * w, 0.435, 0.165), (sx * w, 0.442, -0.170)]
        sweep_uv(m, front, [0.010], 5, uv_iron, 'bay_patio_iron_hardware:iron', caps=True)
    bar_uv(m, (-w, 0.815, -0.235), (w, 0.815, -0.235), 0.016, 0.016, uv_iron, 'bay_patio_iron_hardware:iron')
    for zs, ys in zip((-0.125, -0.045, 0.035, 0.115), (0.448, 0.446, 0.449, 0.447)):
        cube_uv(m, (0.0, ys, zs), (w * 1.94, 0.009, 0.056), uv_bistro, 'bay_patio_bistro_metal:painted-metal')
    for k in range(3):
        t = k / 2.0
        cube_uv(m, (0.0, 0.600 + t * 0.180, -0.198 - t * 0.032), (w * 1.92, 0.052, 0.009),
                uv_bistro, 'bay_patio_bistro_metal:painted-metal', q=Quaternion((1, 0, 0), -0.16))
    m.place(mk, at=(cx, 0.0, cz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def _build_bay_umbrella(m, cx, cz, uv_canvas, uv_cedar, uv_iron):
    """2.24 m diameter octagonal navy & cream striped Sunbrella market umbrella tucked cleanly under pergola."""
    # Weighted cast-iron base + wood pole
    base_prof = [(0.250, 0.000), (0.250, 0.026), (0.220, 0.046), (0.055, 0.068), (0.032, 0.080), (0.032, 0.340)]
    lathe_uv(m, base_prof, 12, uv_iron, 'bay_patio_iron_hardware:iron', at=(cx, 0.0, cz), caps=(True, True))
    lathe_uv(m, [(0.022, 0.335), (0.022, 2.400)], 8, uv_cedar, 'bay_patio_cedar:wood', at=(cx, 0.0, cz), caps=(False, False))
    lathe_uv(m, [(0.038, 1.78), (0.042, 1.83), (0.036, 1.87)], 8, uv_iron, 'bay_patio_iron_hardware:iron', at=(cx, 0.0, cz))

    r_out = 1.12
    phase = math.pi / 8.0
    # 8 wooden radial ribs
    for k in range(8):
        a = phase + TAU * k / 8.0
        ca, sa = math.cos(a), math.sin(a)
        bar_uv(m, (cx + 0.03 * ca, 2.34, cz + 0.03 * sa), (cx + (r_out - 0.04) * ca, 1.98, cz + (r_out - 0.04) * sa),
               0.015, 0.020, uv_cedar, 'bay_patio_cedar:wood')

    # Double-sided octagonal navy/cream striped Sunbrella canopy (mapped radially so stripes run crisp along each gore!)
    u0, v0, u1, v1 = _pad_rect(uv_canvas, 0.015)
    n_circ = 16
    rings_spec = [(0.04, 2.38, 1.0, 0.0), (0.58, 2.18, 0.94, -0.010), (r_out, 1.99, 0.93, -0.018)]
    top_r, bot_r = [], []
    for (rr, yy, ms, sag) in rings_spec:
        rt, rb = [], []
        for s in range(n_circ):
            a = phase + TAU * s / n_circ
            mid = (s % 2) == 1
            rad = rr * (ms if mid else 1.0)
            y_cur = yy + (sag if mid else 0.0)
            rt.append(m.vert((cx + rad * math.cos(a), y_cur, cz + rad * math.sin(a))))
            rb.append(m.vert((cx + rad * math.cos(a), y_cur - 0.008, cz + rad * math.sin(a))))
        top_r.append(rt)
        bot_r.append(rb)
    # Stripes in TR run vertically (varying along U), so mapping radial distance -> U makes concentric tailored
    # horizontal navy/cream stripes around every octagonal gore, mitering crisply at all 8 ribs!
    for k in range(len(top_r) - 1):
        ua = u0 + (u1 - u0) * (k / (len(top_r) - 1))
        ub = u0 + (u1 - u0) * ((k + 1) / (len(top_r) - 1))
        for s in range(n_circ):
            ns = (s + 1) % n_circ
            va = v0 if (s % 2 == 0) else 0.5 * (v0 + v1)
            vb = 0.5 * (v0 + v1) if (s % 2 == 0) else v1
            m.face([top_r[k][s], top_r[k][ns], top_r[k + 1][ns], top_r[k + 1][s]],
                   [(ua, va), (ua, vb), (ub, vb), (ub, va)], 'bay_patio_umbrella_canvas:fabric')
            m.orient_cap(len(m.f) - 1, (0, 1, 0))
            m.face([bot_r[k][s], bot_r[k + 1][s], bot_r[k + 1][ns], bot_r[k][ns]],
                   [(ua, va), (ub, va), (ub, vb), (ua, vb)], 'bay_patio_umbrella_canvas:fabric')
            m.orient_cap(len(m.f) - 1, (0, -1, 0))
    # Short scalloped hanging valance hem around canopy edge
    hem_r = []
    for s in range(n_circ):
        a = phase + TAU * s / n_circ
        mid = (s % 2) == 1
        rad = r_out * (0.935 if mid else 1.003)
        hem_r.append(m.vert((cx + rad * math.cos(a), 1.92 - (0.015 if mid else 0.0), cz + rad * math.sin(a))))
    for s in range(n_circ):
        ns = (s + 1) % n_circ
        a_mid = phase + TAU * (s + 0.5) / n_circ
        m.face([top_r[-1][s], top_r[-1][ns], hem_r[ns], hem_r[s]],
               [(u0, v0), (u0, v1), (u0 + 0.15 * (u1 - u0), v1), (u0 + 0.15 * (u1 - u0), v0)],
               'bay_patio_umbrella_canvas:fabric')
        m.orient_cap(len(m.f) - 1, (math.cos(a_mid), 0.0, math.sin(a_mid)))
    # Finial knob
    lathe_uv(m, [(0.028, 2.38), (0.020, 2.41), (0.028, 2.43), (0.0, 2.46)], 8, uv_cedar, 'bay_patio_cedar:wood', at=(cx, 0.0, cz), caps=(False, False))


def _build_stainless_patio_heater(m, hx, hz, uv_steel, uv_iron):
    """Tall brushed-stainless commercial waterfront mushroom propane patio heater (h = 2.26 m)."""
    prof = [
        (0.235, 0.000), (0.235, 0.045), (0.210, 0.070),
        (0.195, 0.780), (0.165, 0.835), (0.055, 0.860),
        (0.036, 0.880), (0.036, 1.840), (0.075, 1.865),
        (0.118, 1.885), (0.118, 2.095), (0.085, 2.125),
    ]
    lathe_uv(m, prof, 14, uv_steel, 'bay_patio_heater_stainless:metal', at=(hx, 0.0, hz), caps=(True, True))
    # Spun parabolic stainless reflector dome hood (`r = 0.41 m, y = 2.13..2.26 m`)
    dome = [
        (0.415, 2.135), (0.395, 2.165), (0.285, 2.215), (0.145, 2.248), (0.0, 2.260),
    ]
    lathe_uv(m, dome, 16, uv_steel, 'bay_patio_heater_stainless:metal', at=(hx, 0.0, hz), caps=(False, False))
    # Underside of dome so it reads solid from pedestrian eye height
    dome_u = [
        (0.0, 2.248), (0.145, 2.236), (0.285, 2.203), (0.395, 2.155), (0.415, 2.135),
    ]
    lathe_uv(m, dome_u, 16, uv_steel, 'bay_patio_heater_stainless:metal', at=(hx, 0.0, hz), caps=(False, False))
    # 3 emitter guard support struts
    for k in range(3):
        a = TAU * k / 3.0
        ca, sa = math.cos(a), math.sin(a)
        bar_uv(m, (hx + 0.095 * ca, 1.88, hz + 0.095 * sa), (hx + 0.135 * ca, 2.16, hz + 0.135 * sa),
               0.010, 0.010, uv_iron, 'bay_patio_iron_hardware:iron')


def build_ferry_bay_patio(m):
    """5.20 m W x 3.20 m D x 2.75 m H weathered cedar waterfront dining pergola for East Pier (`corridor5`).
    Origin y = 0.0 on pier deck, x in [-2.60, +2.60], z in [-2.25, +0.95] so when placed at v = -48.2 m
    facing East (-n):
      - Back (+Z = +0.95 m) sits at v = -47.25 m (7 cm strictly clear of Ferry Building bay wall at -47.18 m!)
      - Front (-Z = -2.25 m) sits at v = -50.45 m (0.95 m strictly clear of overhang walkway at -51.4 m!)
    """
    # Use a single clean weathered-cedar plank strip (`u in [0.02..0.11]`) for timber beams & rafters so no dark vertical plank gaps streak horizontally!
    uv_cedar_plank = (0.025, 0.515, 0.115, 0.985)
    uv_cedar  = (0.01, 0.51, 0.49, 0.99)
    uv_canvas = (0.51, 0.51, 0.99, 0.99)
    uv_sign   = (0.008, 0.008, 0.492, 0.492)
    uv_steel  = (0.51, 0.26, 0.74, 0.49)
    uv_bistro = (0.76, 0.26, 0.99, 0.49)
    uv_iron   = (0.51, 0.01, 0.99, 0.24)

    # 1. Weathered Cedar Waterfront Pergola Frame (4 corner posts, steel base shoes, knee braces, beams, 9 rafters)
    post_xs = (-2.38, 2.38)
    post_zs = (-1.92, 0.78)
    for px in post_xs:
        for pz in post_zs:
            # Bolted dark-iron base anchor shoe (`y = 0.00..0.16 m`)
            box_uv(m, (px - 0.105, 0.00, pz - 0.105), (px + 0.105, 0.028, pz + 0.105), uv_iron, 'bay_patio_iron_hardware:iron')
            box_uv(m, (px - 0.082, 0.025, pz - 0.082), (px + 0.082, 0.165, pz + 0.082), uv_iron, 'bay_patio_iron_hardware:iron')
            # Sturdy weathered cedar post (`0.14 x 0.14 m`, `y = 0.08..2.60 m`)
            box_uv(m, (px - 0.070, 0.08, pz - 0.070), (px + 0.070, 2.58, pz + 0.070), uv_cedar_plank, 'bay_patio_cedar:wood')
            # Upper iron tie collar
            box_uv(m, (px - 0.078, 2.42, pz - 0.078), (px + 0.078, 2.47, pz + 0.078), uv_iron, 'bay_patio_iron_hardware:iron')
        # Diagonal 45-deg cedar knee braces along X
        sx = -1.0 if px > 0 else 1.0
        for pz in post_zs:
            bar_uv(m, (px, 2.02, pz), (px + sx * 0.44, 2.46, pz), 0.085, 0.085, uv_cedar_plank, 'bay_patio_cedar:wood')

    # Twin longitudinal cedar header girders (`x = -2.60..+2.60`, `y = 2.46..2.63 m`)
    for pz in post_zs:
        box_uv(m, (-2.60, 2.46, pz - 0.085), (2.60, 2.63, pz + 0.085), uv_cedar_plank, 'bay_patio_cedar:wood')
    # Side tie beams along Z (`z = -2.08..+0.92`, `y = 2.46..2.62 m`)
    for px in post_xs:
        box_uv(m, (px - 0.065, 2.46, -2.08), (px + 0.065, 2.62, 0.92), uv_cedar_plank, 'bay_patio_cedar:wood')
    # 9 overhead weathered cedar pergola shade rafters spanning front-to-back (`z = -2.25..+0.95`, `y = 2.62..2.75 m`)
    for k in range(9):
        rx = -2.44 + k * (4.88 / 8.0)
        box_uv(m, (rx - 0.036, 2.62, -2.25), (rx + 0.036, 2.75, 0.95), uv_cedar_plank, 'bay_patio_cedar:wood')

    # Tailored navy & cream striped Sunbrella fabric shade valance along front cedar header (`z = -2.02 m`, `y = 2.26..2.47 m`, 4 crisp tiled bays!)
    for bi in range(4):
        bx0 = -2.30 + bi * (4.60 / 4.0)
        bx1 = bx0 + (4.60 / 4.0)
        front_sign_quad(m, bx0, bx1, 2.26, 2.47, -2.01, uv_canvas, 'bay_patio_umbrella_canvas:fabric', face_front_neg_z=True)
        front_sign_quad(m, bx0, bx1, 2.26, 2.47, -1.99, uv_canvas, 'bay_patio_umbrella_canvas:fabric', face_front_neg_z=False)

    # Low cedar rear privacy windbreak railing (`z = +0.78 m`, `y = 0.08..0.88 m`)
    box_uv(m, (-2.32, 0.82, 0.74), (2.32, 0.88, 0.82), uv_cedar_plank, 'bay_patio_cedar:wood')
    box_uv(m, (-2.32, 0.14, 0.74), (2.32, 0.20, 0.82), uv_cedar_plank, 'bay_patio_cedar:wood')
    for sy in (0.30, 0.46, 0.62, 0.74):
        box_uv(m, (-2.30, sy, 0.765), (2.30, sy + 0.055, 0.795), uv_cedar_plank, 'bay_patio_cedar:wood')

    # (Omitted redundant market umbrella under the already-valanced cedar pergola — clean open bayfront dining bay!)

    # 3. Two Parisian Bistro Tables + Four Slatted Bent-Metal Chairs
    _build_bay_bistro_table(m, -1.18, -0.58, 4.0, uv_bistro, uv_iron)
    _build_bay_bistro_table(m, 0.72, -0.54, -5.0, uv_bistro, uv_iron)
    _build_bay_bistro_chair(m, -1.70, -0.55, 86.0, uv_bistro, uv_iron)
    _build_bay_bistro_chair(m, -0.78, -0.10, -148.0, uv_bistro, uv_iron)
    _build_bay_bistro_chair(m, 0.28, -0.06, 146.0, uv_bistro, uv_iron)
    _build_bay_bistro_chair(m, 1.24, -0.58, -88.0, uv_bistro, uv_iron)

    # 4. Tall Brushed-Stainless Waterfront Patio Heater (`x = +1.86, z = -1.25`)
    _build_stainless_patio_heater(m, 1.86, -1.25, uv_steel, uv_iron)

    # 5. Double-Sided Coastal-Weathered Aluminum `FERRY PLAZA / BAY TRAIL / FERRY GATES B-G` Wayfinding Sign
    # Post terminates cleanly into a bolted saddle collar at `y = 1.28 m` underneath the framed sign so BOTH
    # front and back faces are 100% UNOBSTRUCTED and razor-readable!
    sx, sz = -2.14, -2.14
    lathe_uv(m, [(0.080, 0.0), (0.080, 0.025), (0.032, 0.045), (0.026, 1.265), (0.042, 1.280)], 8, uv_iron,
             'bay_patio_iron_hardware:iron', at=(sx, 0.0, sz), caps=(True, True))
    # 0.68 m x 0.68 m exact 1:1 square coastal aluminum wayfinding sign plate framed in dark iron (`y = 1.28..1.96 m`)
    box_uv(m, (sx - 0.35, 1.27, sz - 0.015), (sx + 0.35, 1.97, sz + 0.015), uv_iron, 'bay_patio_iron_hardware:iron')
    front_sign_quad(m, sx - 0.335, sx + 0.335, 1.285, 1.955, sz - 0.017, uv_sign, 'bay_patio_bistro_metal:painted-metal', face_front_neg_z=True)
    front_sign_quad(m, sx - 0.335, sx + 0.335, 1.285, 1.955, sz + 0.017, uv_sign, 'bay_patio_bistro_metal:painted-metal', face_front_neg_z=False)

    return {
        'front': '-Z (faces East -n toward SF Bay at yaw = ferry_facade_yaw + pi)',
        'widthM': 5.20,
        'depthM': 3.20,
        'heightM': 2.75,
        'bayWallClearZ': 0.95,
        'walkwayClearZ': -2.25,
    }


# ============================================================================ 6. ferryGourmetCounter (<= 5,500 tris)

def build_ferry_gourmet_counter(m):
    """3.70 m W x 1.40 m D x 2.85 m H honey-oak & Carrara marble gourmet bakery and espresso counter
    hero asset for 1F Great Nave alcoves (exact same facing & origin convention as ferryMarketStall-v1.glb).
    Strictly bounded x in [-1.85, +1.85], z in [-0.70, +0.70], y in [0.00, 2.85]. Front faces -Z."""
    # Exact UV rects matching `build_atlas_gourmet_counter`:
    # Pastry shelf rows inside TL [0.00..0.50, 0.5625..1.00]
    uv_pastry_full = (0.006, 0.568, 0.494, 0.994)
    uv_pastry_r0   = (0.006, 0.566, 0.494, 0.650)  # bottom croissants / brie / sourdough
    uv_pastry_r1   = (0.006, 0.654, 0.494, 0.732)  # brie / lattice tart / loaf
    uv_pastry_r2   = (0.006, 0.736, 0.494, 0.814)  # berry tarts / quiche / boules
    uv_pastry_r3   = (0.006, 0.818, 0.494, 0.902)  # danishes / fruit tarts / boules
    uv_pastry_r4   = (0.006, 0.906, 0.494, 0.994)  # top croissants / pastries / boules
    # White ceramic subway tile strips & oak-framed `BAY BAKERY & ESPRESSO` slate chalkboard inside TR
    uv_tile_top    = (0.504, 0.886, 0.996, 0.994)
    uv_tile_bot    = (0.504, 0.566, 0.996, 0.664)
    uv_tile_side   = (0.504, 0.566, 0.564, 0.994)
    uv_chalk_slate = (0.583, 0.683, 0.916, 0.868)  # exact 1.56:1 matte black slate chalkboard
    # Veined Carrara marble countertop slab & vertical golden honey-oak slats inside ML
    uv_marble      = (0.006, 0.426, 0.494, 0.558)
    uv_slats       = (0.006, 0.130, 0.494, 0.416)
    uv_oak_plain   = (0.818, 0.008, 0.870, 0.056)  # clean ungrooved golden honey-oak timber grain!
    # Gourmet pantry & espresso bar back shelving inside MR
    uv_pantry      = (0.504, 0.130, 0.996, 0.558)
    # Bottom hardware strip [0.00..0.125]
    uv_stainless   = (0.008, 0.008, 0.242, 0.118)
    uv_brass       = (0.258, 0.008, 0.492, 0.118)
    uv_bronze      = (0.508, 0.008, 0.742, 0.118)
    uv_glass       = (0.758, 0.068, 0.992, 0.118)
    uv_porcelain   = (0.756, 0.008, 0.808, 0.056)
    uv_spot_lens   = (0.882, 0.008, 0.932, 0.056)
    uv_beans       = (0.942, 0.008, 0.992, 0.056)

    # 1. Recessed Dark-Bronze Toe-Kick & Vertical Golden Honey-Oak Slatted Counter Base (`y = 0.00..0.90`)
    box_uv(m, (-1.70, 0.00, -0.54), (1.70, 0.10, 0.04), uv_bronze, 'gourmet_bronze_canopy:bronze')
    # Solid honey-oak counter core (`x in [-1.74, +1.74], z in [-0.62, +0.06], y in [0.10, 0.89]`)
    box_uv(m, (-1.74, 0.10, -0.61), (1.74, 0.89, 0.06), uv_oak_plain, 'gourmet_honey_oak:wood')
    # Two crisp tiled vertical honey-oak slatted front panels (1:1 slat density!) + side slatted returns
    front_sign_quad(m, 0.00, 1.74, 0.10, 0.89, -0.614, uv_slats, 'gourmet_honey_oak:wood', face_front_neg_z=True)
    front_sign_quad(m, -1.74, 0.00, 0.10, 0.89, -0.614, uv_slats, 'gourmet_honey_oak:wood', face_front_neg_z=True)
    quad_uv(m, (1.744, 0.10, 0.05), (1.744, 0.10, -0.61), (1.744, 0.89, -0.61), (1.744, 0.89, 0.05), uv_slats, 'gourmet_honey_oak:wood', outward=(1, 0, 0))
    quad_uv(m, (-1.744, 0.10, -0.61), (-1.744, 0.10, 0.05), (-1.744, 0.89, 0.05), (-1.744, 0.89, -0.61), uv_slats, 'gourmet_honey_oak:wood', outward=(-1, 0, 0))
    # Slim brass architectural reveal shadow-line strip beneath the Carrara marble countertop
    box_uv(m, (-1.75, 0.885, -0.626), (1.75, 0.902, 0.065), uv_brass, 'gourmet_stainless_brass:metal')

    # Gleaming brushed-brass customer footrail (`z = -0.674 m`, foot pads strictly inside `z >= -0.70 m`!)
    lathe_uv(m, [(0.017, -1.64), (0.017, 1.64)], 10, uv_brass, 'gourmet_stainless_brass:metal', at=(0.0, 0.17, -0.674), axis=(1, 0, 0))
    for fx in (-1.42, -0.48, 0.48, 1.42):
        bar_uv(m, (fx, 0.17, -0.674), (fx, 0.17, -0.580), 0.018, 0.018, uv_brass, 'gourmet_stainless_brass:metal')
        bar_uv(m, (fx, 0.00, -0.674), (fx, 0.17, -0.674), 0.018, 0.018, uv_brass, 'gourmet_stainless_brass:metal')
        lathe_uv(m, [(0.025, 0.00), (0.025, 0.012), (0.018, 0.020)], 8, uv_brass, 'gourmet_stainless_brass:metal', at=(fx, 0.0, -0.674))

    # 2. Thick Veined Carrara Marble Countertop Slab (`y = 0.90..0.96 m`, stepped bullnose profile)
    box_uv(m, (-1.79, 0.902, -0.655), (1.79, 0.948, 0.080), uv_marble, 'gourmet_marble_tile:stone')
    box_uv(m, (-1.78, 0.948, -0.646), (1.78, 0.960, 0.072), uv_marble, 'gourmet_marble_tile:stone')

    # 3. Open-Front Brushed-Brass & Low-Iron Glass Pastry Display Showcase (viewer's LEFT/CENTER: `x in [-0.46, +1.66]`)
    # Uses open-front sneeze-guard + full glass roof + slim corner cheek fins so golden croissants, sourdough,
    # fruit tarts & cheese shelves remain 100% vividly unobstructed in `eo-render` while flashing crisp specular glass!
    vx0, vx1 = -0.46, 1.66
    vz0, vz1 = -0.60, -0.02
    vy0, vy1 = 0.96, 1.60
    # Gleaming brushed-brass corner & center vertical mullions + upper rectangular showcase frame
    for px in (vx0, 0.60, vx1):
        box_uv(m, (px - 0.014, vy0, vz0 - 0.014), (px + 0.014, vy1, vz0 + 0.014), uv_brass, 'gourmet_stainless_brass:metal')
        box_uv(m, (px - 0.014, vy0, vz1 - 0.014), (px + 0.014, vy1, vz1 + 0.014), uv_brass, 'gourmet_stainless_brass:metal')
    box_uv(m, (vx0 - 0.016, vy1 - 0.016, vz0 - 0.016), (vx1 + 0.016, vy1 + 0.012, vz0 + 0.016), uv_brass, 'gourmet_stainless_brass:metal')
    box_uv(m, (vx0 - 0.016, vy1 - 0.016, vz1 - 0.016), (vx1 + 0.016, vy1 + 0.012, vz1 + 0.016), uv_brass, 'gourmet_stainless_brass:metal')
    for px in (vx0, vx1):
        box_uv(m, (px - 0.016, vy1 - 0.016, vz0), (px + 0.016, vy1 + 0.012, vz1), uv_brass, 'gourmet_stainless_brass:metal')
        box_uv(m, (px - 0.014, vy0, vz0), (px + 0.014, vy0 + 0.022, vz1), uv_brass, 'gourmet_stainless_brass:metal')

    # Clean honed Carrara marble interior backdrop behind the 3 pastry tiers (zero double-exposed backdrop!)
    front_sign_quad(m, vx0 + 0.016, vx1 - 0.016, vy0 + 0.01, vy1 - 0.015, -0.036, uv_marble, 'gourmet_marble_tile:stone', face_front_neg_z=True)
    # 3 stepped Carrara marble display shelves with 3D sloped golden pastry & cheese beds angled toward shopper
    tiers = [
        (0.975, -0.56, -0.04, uv_pastry_r0),  # lower tier: croissants, brie & cheddar, sourdough boules
        (1.175, -0.50, -0.04, uv_pastry_r2),  # mid tier: berry tarts, quiche, golden loaves
        (1.375, -0.44, -0.04, uv_pastry_r4),  # upper tier: butter croissants, danishes, artisan sourdough
    ]
    for (sy, zf, zb, uv_row) in tiers:
        # Thin veined Carrara marble display shelf deck with brass front trim strip
        box_uv(m, (vx0 + 0.016, sy, zf), (vx1 - 0.016, sy + 0.022, zb), uv_marble, 'gourmet_marble_tile:stone')
        box_uv(m, (vx0 + 0.016, sy, zf - 0.008), (vx1 - 0.016, sy + 0.024, zf + 0.004), uv_brass, 'gourmet_stainless_brass:metal')
        # Mounded 3D sloped pastry/sourdough bed facing viewer (-Z / +Y) so golden crust reads crisply at any angle!
        quad_uv(
            m,
            (vx1 - 0.024, sy + 0.024, zf + 0.016),
            (vx0 + 0.024, sy + 0.024, zf + 0.016),
            (vx0 + 0.024, sy + 0.165, zb - 0.008),
            (vx1 - 0.024, sy + 0.165, zb - 0.008),
            uv_row, 'gourmet_artisan_pastry:fabric', outward=(0, 1, -0.42),
        )
    # Crystal-clear low-iron tempered vitrine glass roof + angled upper sneeze shield + slim side corner cheeks
    box_uv(m, (vx0 + 0.015, vy1 - 0.006, vz0 + 0.015), (vx1 - 0.015, vy1 + 0.006, vz1 - 0.015), uv_glass, 'gourmet_vitrine_glass:clear-glass')
    # Angled upper sneeze-guard visor (`y = 1.485..1.595`, front lip strictly inside `z >= -0.625 m`)
    quad_uv(
        m,
        (vx1 - 0.016, 1.485, vz0 - 0.022),
        (vx0 + 0.016, 1.485, vz0 - 0.022),
        (vx0 + 0.016, vy1 - 0.005, vz0 + 0.005),
        (vx1 - 0.016, vy1 - 0.005, vz0 + 0.005),
        uv_glass, 'gourmet_vitrine_glass:clear-glass', outward=(0, 0.25, -1),
    )
    # Slim outer side glass cheeks (`z = -0.58..-0.40`)
    for px in (vx0 + 0.005, vx1 - 0.005):
        box_uv(m, (px - 0.005, vy0 + 0.022, vz0 + 0.016), (px + 0.005, vy1 - 0.016, -0.40), uv_glass, 'gourmet_vitrine_glass:clear-glass')

    # 4. Brushed Stainless-Steel Commercial Dual-Group Espresso Machine + Coffee Hopper Grinder (viewer's RIGHT: `x in [-1.68, -0.60]`)
    # Lower stainless drip-tray plinth + dark-bronze slotted drip grate + stepped commercial boiler chassis
    box_uv(m, (-1.34, 0.960, -0.52), (-0.60, 1.035, -0.04), uv_stainless, 'gourmet_stainless_brass:metal')
    box_uv(m, (-1.30, 1.033, -0.50), (-0.64, 1.044, -0.37), uv_bronze, 'gourmet_bronze_canopy:bronze')
    box_uv(m, (-1.32, 1.035, -0.37), (-0.62, 1.425, -0.05), uv_stainless, 'gourmet_stainless_brass:metal')
    # Sleek dark-bronze side cheek panels & recessed lower backplate shadow cavity behind brew groups
    box_uv(m, (-1.345, 1.035, -0.38), (-1.318, 1.440, -0.04), uv_bronze, 'gourmet_bronze_canopy:bronze')
    box_uv(m, (-0.622, 1.035, -0.38), (-0.595, 1.440, -0.04), uv_bronze, 'gourmet_bronze_canopy:bronze')
    box_uv(m, (-1.28, 1.045, -0.375), (-0.66, 1.245, -0.358), uv_bronze, 'gourmet_bronze_canopy:bronze')
    box_uv(m, (-1.34, 1.380, -0.47), (-0.60, 1.455, -0.04), uv_stainless, 'gourmet_stainless_brass:metal')
    # Center twin circular brass-bezel boiler pressure gauges + dark nameplate strip on espresso fascia
    box_uv(m, (-1.03, 1.390, -0.474), (-0.91, 1.442, -0.464), uv_bronze, 'gourmet_bronze_canopy:bronze')
    lathe_uv(m, [(0.024, 0.0), (0.024, 0.010), (0.018, 0.012)], 10, uv_brass, 'gourmet_stainless_brass:metal',
             at=(-0.97, 1.315, -0.468), axis=(0, 0, -1), caps=(False, True))
    # Brass cup-warmer perimeter guard rail atop espresso machine (`y = 1.485`)
    for (p0, p1) in [
        ((-1.32, 1.485, -0.44), (-0.62, 1.485, -0.44)),
        ((-1.32, 1.485, -0.06), (-0.62, 1.485, -0.06)),
        ((-1.32, 1.485, -0.44), (-1.32, 1.485, -0.06)),
        ((-0.62, 1.485, -0.44), (-0.62, 1.485, -0.06)),
    ]:
        bar_uv(m, p0, p1, 0.012, 0.012, uv_brass, 'gourmet_stainless_brass:metal')
    # Twin cylindrical stainless brew group heads + angled honey-oak handled portafilters + curved steam wands
    for gx in (-1.13, -0.81):
        lathe_uv(m, [(0.046, 0.0), (0.046, 0.095), (0.036, 0.115)], 12, uv_stainless, 'gourmet_stainless_brass:metal', at=(gx, 1.25, -0.43))
        bar_uv(m, (gx, 1.25, -0.43), (gx, 1.19, -0.57), 0.018, 0.018, uv_oak_plain, 'gourmet_honey_oak:wood')
    for sx in (-1.26, -0.68):
        wand = [(sx, 1.34, -0.40), (sx, 1.23, -0.47), (sx, 1.11, -0.49)]
        sweep_uv(m, wand, [0.008], 6, uv_stainless, 'gourmet_stainless_brass:metal')
    # Stacked glazed porcelain espresso cups warming on top of espresso machine (`y = 1.455`)
    for cx_cup in (-1.18, -1.04, -0.90, -0.76):
        cup_p = [(0.028, 0.0), (0.034, 0.056), (0.030, 0.058)]
        lathe_uv(m, cup_p, 10, uv_porcelain, 'gourmet_marble_tile:stone', at=(cx_cup, 1.455, -0.24), caps=(False, True))
    # Companion commercial conical espresso grinder + roasted beans inside clear smoked-glass bean hopper (`x = -1.54, z = -0.26`)
    grinder_prof = [
        (0.095, 0.000), (0.095, 0.045), (0.078, 0.080), (0.072, 0.300),
        (0.084, 0.320), (0.052, 0.355),
    ]
    lathe_uv(m, grinder_prof, 12, uv_bronze, 'gourmet_bronze_canopy:bronze', at=(-1.54, 0.96, -0.26), caps=(True, True))
    # Dark roasted whole espresso bean mound visible inside lower half of conical hopper
    beans_prof = [(0.044, 0.355), (0.086, 0.470), (0.055, 0.488), (0.0, 0.492)]
    lathe_uv(m, beans_prof, 12, uv_beans, 'gourmet_honey_oak:wood', at=(-1.54, 0.96, -0.26), caps=(False, False))
    hopper_prof = [(0.048, 0.352), (0.105, 0.545), (0.105, 0.575), (0.0, 0.580)]
    lathe_uv(m, hopper_prof, 14, uv_glass, 'gourmet_vitrine_glass:clear-glass', at=(-1.54, 0.96, -0.26), caps=(False, False))

    # 5. Back Credenza, Glazed White Ceramic Subway-Tile Wall, Framed `BAY BAKERY & ESPRESSO` Chalkboard
    #    & Warm Honey-Oak Gourmet Pantry Shelving (`z = +0.46..+0.70 m`, leaving a clean `0.40 m` barista
    #    aisle `z = +0.06..+0.46 m` directly behind the pastry & espresso counter for live serving staff!).
    box_uv(m, (-1.80, 0.00, 0.46), (1.80, 0.90, 0.70), uv_oak_plain, 'gourmet_honey_oak:wood')
    box_uv(m, (-1.80, 0.90, 0.45), (1.80, 0.96, 0.70), uv_marble, 'gourmet_marble_tile:stone')
    # Solid rear structural wall backing (`z = +0.62..+0.70, y = 0.96..2.68`)
    box_uv(m, (-1.82, 0.96, 0.62), (1.82, 2.68, 0.70), uv_bronze, 'gourmet_bronze_canopy:bronze')

    # 5a. Viewer's LEFT/CENTER Back Wall (`x in [-0.14, +1.78]`): White glazed ceramic subway tile surrounding
    #     the raised 3D oak-framed `BAY BAKERY & ESPRESSO` black slate menu chalkboard!
    cb_x0, cb_x1 = 0.14, 1.48
    cb_y0, cb_y1 = 1.62, 2.48
    front_sign_quad(m, -0.14, 1.78, 0.96, cb_y0, 0.616, uv_tile_bot, 'gourmet_marble_tile:stone', face_front_neg_z=True)
    front_sign_quad(m, -0.14, 1.78, cb_y1, 2.68, 0.616, uv_tile_top, 'gourmet_marble_tile:stone', face_front_neg_z=True)
    front_sign_quad(m, -0.14, cb_x0, cb_y0, cb_y1, 0.616, uv_tile_side, 'gourmet_marble_tile:stone', face_front_neg_z=True)
    front_sign_quad(m, cb_x1, 1.78, cb_y0, cb_y1, 0.616, uv_tile_side, 'gourmet_marble_tile:stone', face_front_neg_z=True)
    # Raised 3D golden honey-oak chalkboard mitered perimeter frame (`z = 0.588..0.618`)
    fw = 0.036
    box_uv(m, (cb_x0 - fw, cb_y0 - fw, 0.588), (cb_x1 + fw, cb_y0, 0.618), uv_oak_plain, 'gourmet_honey_oak:wood')
    box_uv(m, (cb_x0 - fw, cb_y1, 0.588), (cb_x1 + fw, cb_y1 + fw, 0.618), uv_oak_plain, 'gourmet_honey_oak:wood')
    box_uv(m, (cb_x0 - fw, cb_y0, 0.588), (cb_x0, cb_y1, 0.618), uv_oak_plain, 'gourmet_honey_oak:wood')
    box_uv(m, (cb_x1, cb_y0, 0.588), (cb_x1 + fw, cb_y1, 0.618), uv_oak_plain, 'gourmet_honey_oak:wood')
    # Crisp unmirrored right-side-up `BAY BAKERY & ESPRESSO` matte black slate chalkboard quad!
    front_sign_quad(m, cb_x0, cb_x1, cb_y0, cb_y1, 0.594, uv_chalk_slate, 'gourmet_chalkboard_slate:painted-metal', face_front_neg_z=True)

    # 5b. Viewer's RIGHT Back Wall (`x in [-1.78, -0.16]`): Warm honey-oak gourmet pantry & espresso bar shelving
    box_uv(m, (-1.78, 0.96, 0.48), (-0.16, 2.66, 0.618), uv_oak_plain, 'gourmet_honey_oak:wood')
    front_sign_quad(m, -1.75, -0.19, 0.99, 2.61, 0.476, uv_pantry, 'gourmet_honey_oak:wood', face_front_neg_z=True)
    # 5 real 3D protruding clean honey-oak shelf ledges aligned seamlessly with the pantry shelf planks!
    for sy in (1.03, 1.44, 1.80, 2.18, 2.61):
        box_uv(m, (-1.78, sy, 0.36), (-0.16, sy + 0.036, 0.49), uv_oak_plain, 'gourmet_honey_oak:wood')
    # 3D glossy olive-oil bottles & gleaming brass coffee canisters aligned cleanly on viewer-left of pantry (`x = -0.30..-0.54`)
    for bx in (-0.30, -0.40, -0.50):
        btl = [(0.028, 0.0), (0.028, 0.15), (0.012, 0.20), (0.011, 0.25), (0.014, 0.26)]
        lathe_uv(m, btl, 8, uv_glass, 'gourmet_vitrine_glass:clear-glass', at=(bx, 2.216, 0.415), caps=(False, True))
    for cx_can in (-0.32, -0.46):
        lathe_uv(m, [(0.044, 0.0), (0.044, 0.145), (0.040, 0.158)], 10, uv_brass, 'gourmet_stainless_brass:metal', at=(cx_can, 1.476, 0.415), caps=(False, True))

    # 6. Dark-Bronze Architectural Canopy Header Rail, Cantilevered Side Tie Beams & Recessed Brass Spotlights (`y = 2.66..2.85 m`)
    #    Side pilasters sit flush at the rear counter line (`z = -0.04..+0.04` & `+0.56..+0.70`) so NO front corner
    #    post ever bisects `BAY BAKERY & ESPRESSO` from oblique nave camera angles!
    for sx in (-1.0, 1.0):
        x0, x1 = (sx * 1.77, sx * 1.85) if sx > 0 else (sx * 1.85, sx * 1.77)
        box_uv(m, (x0, 0.00, 0.56), (x1, 2.70, 0.70), uv_bronze, 'gourmet_bronze_canopy:bronze')
        box_uv(m, (x0, 0.00, -0.04), (x1, 2.70, 0.04), uv_bronze, 'gourmet_bronze_canopy:bronze')
        # Cantilevered side overhead bronze tie beam supporting the forward canopy fascia cleanly out to `z = -0.70`
        box_uv(m, (x0, 2.62, -0.70), (x1, 2.70, 0.70), uv_bronze, 'gourmet_bronze_canopy:bronze')
    # Full-width dark-bronze architectural canopy header beam (`x in [-1.85, +1.85], z in [-0.70, +0.70], y in [2.68, 2.85]`)
    box_uv(m, (-1.85, 2.70, -0.70), (1.85, 2.85, 0.70), uv_bronze, 'gourmet_bronze_canopy:bronze')
    # Recessed warm honey-oak canopy soffit underside (`y = 2.665..2.70`) + brass cornice accent rule
    box_uv(m, (-1.78, 2.665, -0.64), (1.78, 2.700, 0.62), uv_oak_plain, 'gourmet_honey_oak:wood')
    box_uv(m, (-1.85, 2.680, -0.700), (1.85, 2.712, -0.665), uv_brass, 'gourmet_stainless_brass:metal')
    # Three recessed spun-brass downward soffit spotlights illuminating pastry showcase & espresso bar
    for lx in (-1.05, 0.05, 1.05):
        can_prof = [(0.056, 0.000), (0.056, 0.012), (0.044, 0.036), (0.038, 0.036)]
        lathe_uv(m, can_prof, 12, uv_brass, 'gourmet_stainless_brass:metal', at=(lx, 2.666, -0.32), axis=(0, -1, 0), caps=(False, False))
        # Warm honey-gold spotlight optical lens disk facing down (-Y)
        lathe_uv(m, [(0.038, 0.0), (0.038, 0.006)], 10, uv_spot_lens, 'gourmet_vitrine_glass:clear-glass', at=(lx, 2.634, -0.32), caps=(True, False))

    return {
        'front': '-Z (faces into Great Nave concourse; matches ferryMarketStall-v1.glb orientation)',
        'widthM': 3.70,
        'depthM': 1.40,
        'heightM': 2.85,
    }


# ============================================================================ 7. ferryBistroSet (<= 4,500 tris)

def _build_parisian_rattan_chair(m, cx, cz, yaw_deg, uv_rattan, uv_oak):
    """Sculpted Parisian bentwood honey-oak & black-and-white woven French rattan bistro chair.
    Origin y = 0.0 grounded cleanly on floor, seat at y = 0.45 m, arched backrest to y = 0.87 m.
    Local chair faces +Z (front of seat at +Z, curved backrest at -Z)."""
    mk = m.mark()
    w = 0.195
    # 1. Four steam-bent honey-oak tubular legs + curved arched rear backrest hoop (`sweep_uv`)
    for sx in (-1.0, 1.0):
        # Continuous steam-bent rear leg sweeping smoothly up into backrest stile
        rear_pts = bez([
            (sx * (w + 0.020), 0.000, -0.215),
            (sx * (w + 0.004), 0.240, -0.185),
            (sx * (w - 0.002), 0.470, -0.178),
            (sx * (w - 0.006), 0.785, -0.232),
        ], 7)
        sweep_uv(m, rear_pts, [0.013, 0.013, 0.012, 0.012, 0.012, 0.012, 0.012, 0.011], 6, uv_oak, 'bistro_honey_oak:wood', caps=True)
        # Tapered front bentwood leg rising smoothly into curved side seat rail
        front_pts = bez([
            (sx * (w + 0.010), 0.000, 0.175),
            (sx * (w + 0.003), 0.215, 0.168),
            (sx * w,           0.422, 0.164),
            (sx * w,           0.438, -0.172),
        ], 6)
        sweep_uv(m, front_pts, [0.012], 6, uv_oak, 'bistro_honey_oak:wood', caps=True)
    # Smooth 16-segment steam-bent oval under-seat stretcher ring (`y = 0.23 m`) welded cleanly into all 4 legs!
    ring_pts = []
    for k in range(17):
        a = TAU * k / 16.0
        ring_pts.append(((w + 0.002) * math.cos(a), 0.230, -0.008 + 0.174 * math.sin(a)))
    sweep_uv(m, ring_pts, [0.009], 5, uv_oak, 'bistro_honey_oak:wood', caps=False)
    # Sweeping Parisian bentwood top arch connecting left & right backrest stiles (`y = 0.785..0.870`)
    arch_pts = bez([
        (-w + 0.006, 0.785, -0.232),
        (-w * 0.55,  0.882, -0.245),
        ( w * 0.55,  0.882, -0.245),
        ( w - 0.006, 0.785, -0.232),
    ], 7)
    sweep_uv(m, arch_pts, [0.012], 6, uv_oak, 'bistro_honey_oak:wood', caps=True)
    # Front & rear bentwood seat perimeter crossbars
    bar_uv(m, (-w, 0.435, 0.166), (w, 0.435, 0.166), 0.022, 0.022, uv_oak, 'bistro_honey_oak:wood')
    bar_uv(m, (-w, 0.438, -0.172), (w, 0.438, -0.172), 0.022, 0.022, uv_oak, 'bistro_honey_oak:wood')

    # 2. Contoured Woven French Rattan Seat Panel (`y = 0.442..0.464`, superellipse rounded square)
    sq_seat = superellipse(4.2)
    seat_prof = [(0.178, 0.440), (0.194, 0.447), (0.196, 0.456), (0.186, 0.463)]
    lathe_uv(m, seat_prof, 16, uv_rattan, 'bistro_rattan_weave:fabric', at=(0.0, 0.0, -0.005), shape=sq_seat, caps=(True, True), pad=0.03)

    # 3. Sculpted Curved Woven French Rattan Backrest Panel (`y = 0.56..0.845`, subtly wrapped in XZ around sitter!)
    u0, v0, u1, v1 = _pad_rect(uv_rattan, 0.06)
    nx, ny = 6, 4
    # Front (+Z toward sitter) and back (-Z outward) curved sheets + thin perimeter thickness
    for side_sign in (1.0, -1.0):
        grid = []
        for iy in range(ny + 1):
            ty = iy / ny
            row = []
            # Subtle arched top silhouette
            y_base = 0.565 + ty * 0.265
            z_tilt = -0.192 - ty * 0.044
            for ix in range(nx + 1):
                tx = ix / nx
                s = tx * 2.0 - 1.0  # -1..+1
                x_p = s * (w - 0.012)
                # Gentle ergonomic lumbar curve backward at center, forward at edges
                z_curve = -0.028 * (1.0 - s * s)
                y_arch = 0.022 * (1.0 - s * s) * ty
                row.append(m.vert((x_p, y_base + y_arch, z_tilt + z_curve + side_sign * 0.008)))
            grid.append(row)
        for iy in range(ny):
            va = v0 + (v1 - v0) * (iy / ny)
            vb = v0 + (v1 - v0) * ((iy + 1) / ny)
            for ix in range(nx):
                ua = u0 + (u1 - u0) * (ix / nx)
                ub = u0 + (u1 - u0) * ((ix + 1) / nx)
                a, b, c, d = grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]
                m.face([a, b, c, d], [(ua, va), (ub, va), (ub, vb), (ua, vb)], 'bistro_rattan_weave:fabric')
                m.orient_cap(len(m.f) - 1, (0, 0, side_sign))

    m.place(mk, at=(cx, 0.0, cz), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def _build_bistro_aframe_sign(m, ax, az, yaw_deg, uv_chalk, uv_oak, uv_brass, uv_iron):
    """Companion standing wooden A-frame chalkboard menu stand (`0.52 m W x 0.92 m H`, grounded at y = 0.0)
    with crisp RIGHT-SIDE-UP, UNMIRRORED `FERRY BUILDING MARKETPLACE` chalkboard graphics on BOTH sloped faces!"""
    mk = m.mark()
    hw = 0.255     # 0.51 m total width (including frame stiles -> 0.52 m)
    h_top = 0.915  # 0.92 m apex height
    z_foot = 0.215 # half-spread at floor (`0.43 m` foot stance)
    z_top = 0.018  # half-thickness at hinged apex

    def z_at(y):
        t = y / h_top
        return z_foot * (1.0 - t) + z_top * t

    # 1. Left & right sloped honey-oak outer frame legs + cross rails on BOTH faces (`s_z = -1` front, `+1` back)
    for sz in (-1.0, 1.0):
        for sx in (-1.0, 1.0):
            p_bot = (sx * hw, 0.000, sz * z_foot)
            p_top = (sx * hw, h_top, sz * z_top)
            bar_uv(m, p_bot, p_top, 0.032, 0.026, uv_oak, 'bistro_honey_oak:wood')
        # Horizontal wooden rails framing chalkboard panel (`y = 0.19` bottom rail, `y = 0.875` top rail)
        for ry in (0.195, 0.875):
            bar_uv(m, (-hw, ry, sz * z_at(ry)), (hw, ry, sz * z_at(ry)), 0.030, 0.026, uv_oak, 'bistro_honey_oak:wood')

    # 2. Slim flush brass apex hinges (`y = 0.892..0.916`) & twin dark cast-iron side spreader stays (`y = 0.31`)
    for sx in (-0.15, 0.15):
        box_uv(m, (sx - 0.024, 0.896, -0.024), (sx + 0.024, 0.915, 0.024), uv_brass, 'bistro_brass_rim:metal')
    for sx in (-1.0, 1.0):
        z_st = z_at(0.31)
        bar_uv(m, (sx * (hw - 0.005), 0.31, -z_st), (sx * (hw - 0.005), 0.31, z_st), 0.009, 0.014, uv_iron, 'bistro_cast_iron_base:iron')

    # 3. Sloped wooden backing boards + crisp RIGHT-SIDE-UP UNMIRRORED `FERRY BUILDING MARKETPLACE` chalkboard quads!
    # Panel span: `x in [-0.240, +0.240]` (0.48 m W), `y in [0.215, 0.855]` (sloped length = 0.654 m -> crisp balanced aspect!)
    pw = 0.240
    py0, py1 = 0.215, 0.855
    zb0, zb1 = z_at(py0), z_at(py1)
    slope_dy = py1 - py0
    slope_dz = zb0 - zb1
    # Front sloped face (normal points `-Z` and slightly `+Y`): viewer stands at `-Z` looking `+Z` -> LEFT = `+X`, RIGHT = `-X`!
    zf0, zf1 = -(zb0 + 0.015), -(zb1 + 0.015)
    quad_uv(
        m,
        ( pw, py0, zf0),   # BL from viewer -> (u0, v0)
        (-pw, py0, zf0),   # BR from viewer -> (u1, v0)
        (-pw, py1, zf1),   # TR from viewer -> (u1, v1)
        ( pw, py1, zf1),   # TL from viewer -> (u0, v1)
        uv_chalk, 'bistro_chalkboard_slate:painted-metal', outward=(0.0, slope_dz, -slope_dy),
    )
    # Inner back of front board (closes solid backing)
    quad_uv(
        m,
        (-pw, py0, zf0 + 0.018), (pw, py0, zf0 + 0.018), (pw, py1, zf1 + 0.018), (-pw, py1, zf1 + 0.018),
        uv_oak, 'bistro_honey_oak:wood', outward=(0.0, -slope_dz, slope_dy),
    )
    # Back sloped face (normal points `+Z` and slightly `+Y`): viewer stands at `+Z` looking `-Z` -> LEFT = `-X`, RIGHT = `+X`!
    zr0, zr1 = +(zb0 + 0.015), +(zb1 + 0.015)
    quad_uv(
        m,
        (-pw, py0, zr0),   # BL from viewer -> (u0, v0)
        ( pw, py0, zr0),   # BR from viewer -> (u1, v0)
        ( pw, py1, zr1),   # TR from viewer -> (u1, v1)
        (-pw, py1, zr1),   # TL from viewer -> (u0, v1)
        uv_chalk, 'bistro_chalkboard_slate:painted-metal', outward=(0.0, slope_dz, slope_dy),
    )
    quad_uv(
        m,
        (pw, py0, zr0 - 0.018), (-pw, py0, zr0 - 0.018), (-pw, py1, zr1 - 0.018), (pw, py1, zr1 - 0.018),
        uv_oak, 'bistro_honey_oak:wood', outward=(0.0, -slope_dz, -slope_dy),
    )

    m.place(mk, at=(ax, 0.0, az), q=Quaternion((0, 1, 0), math.radians(yaw_deg)))


def build_ferry_bistro_set(m):
    """1.55 m W x 1.32 m D x 1.10 m H compact Parisian woven French rattan bistro set + companion
    standing A-frame chalkboard menu sign for 1F Great Nave alcove flanks.
    Strictly bounded x in [-0.775, +0.775], z in [-0.64, +0.68], y in [0.00, 1.10]. Front faces -Z."""
    uv_marble    = (0.008, 0.570, 0.492, 0.992)
    uv_rattan    = (0.508, 0.570, 0.992, 0.992)
    uv_chalk     = (0.006, 0.130, 0.494, 0.558)
    uv_oak       = (0.508, 0.132, 0.742, 0.556)
    uv_daisies   = (0.758, 0.132, 0.992, 0.556)
    uv_brass     = (0.008, 0.008, 0.242, 0.118)
    uv_iron      = (0.258, 0.008, 0.492, 0.118)
    uv_porcelain = (0.508, 0.008, 0.618, 0.118)
    uv_crema     = (0.632, 0.008, 0.742, 0.118)
    uv_vase      = (0.758, 0.008, 0.992, 0.118)

    # 1. Square Veined Carrara Marble Bistro Café Table (`0.78 m x 0.78 m`, `y = 0.74 m`, centered at `tx = +0.34, tz = +0.01`)
    tx, tz = 0.34, 0.01
    sq_tbl = superellipse(7.0)
    # Beveled Carrara marble tabletop slab (`0.77 m x 0.77 m`, `y = 0.720..0.748 m`)
    slab_prof = [(0.370, 0.720), (0.382, 0.724), (0.384, 0.742), (0.378, 0.748)]
    lathe_uv(m, slab_prof, 24, uv_marble, 'bistro_carrara_marble:stone', at=(tx, 0.0, tz), shape=sq_tbl, caps=(True, True), pad=0.02)
    # Gleaming brushed-brass perimeter rim band hugging the marble slab edge (`r = 0.390 m`)
    rim_prof = [(0.384, 0.716), (0.391, 0.720), (0.391, 0.743), (0.384, 0.745)]
    lathe_uv(m, rim_prof, 24, uv_brass, 'bistro_brass_rim:metal', at=(tx, 0.0, tz), shape=sq_tbl, caps=(False, False), pad=0.02)
    # Parisian cast-iron fluted pedestal column + decorative collar rings + 4 curved scroll claw feet grounded at y = 0.0!
    ped_prof = [
        (0.088, 0.055), (0.098, 0.095), (0.070, 0.155), (0.050, 0.215),
        (0.036, 0.255), (0.036, 0.620), (0.054, 0.655), (0.044, 0.680),
        (0.115, 0.706), (0.125, 0.720),
    ]
    lathe_uv(m, ped_prof, 14, uv_iron, 'bistro_cast_iron_base:iron', at=(tx, 0.0, tz), caps=(True, True))
    for k in range(4):
        a = (k * 0.5 + 0.25) * math.pi
        ca, sa = math.cos(a), math.sin(a)
        foot_pts = bez([
            (tx + 0.055 * ca, 0.145, tz + 0.055 * sa),
            (tx + 0.135 * ca, 0.115, tz + 0.135 * sa),
            (tx + 0.210 * ca, 0.055, tz + 0.210 * sa),
            (tx + 0.232 * ca, 0.008, tz + 0.232 * sa),
        ], 5)
        sweep_uv(m, foot_pts, [0.017, 0.015, 0.014, 0.013, 0.013, 0.014], 6, uv_iron, 'bistro_cast_iron_base:iron', caps=True)
        # Grounded circular cast-iron foot pad flush at y = 0.0
        lathe_uv(m, [(0.024, 0.000), (0.024, 0.012), (0.016, 0.018)], 8, uv_iron, 'bistro_cast_iron_base:iron',
                 at=(tx + 0.232 * ca, 0.0, tz + 0.232 * sa), caps=(True, True))

    # 2. Clear Architectural Glass Flower Vase with Vibrant Sunlit Yellow Daisy Bouquet (`y = 0.748..1.08 m`)
    vx, vz = tx - 0.02, tz + 0.03
    vase_prof = [
        (0.042, 0.000), (0.048, 0.022), (0.054, 0.075), (0.044, 0.130),
        (0.052, 0.165), (0.046, 0.168), (0.040, 0.132),
    ]
    lathe_uv(m, vase_prof, 14, uv_vase, 'bistro_vase_glass:clear-glass', at=(vx, 0.748, vz), caps=(True, False))
    # Slender leafy stems rising from inside the glass vase into an airy multi-bloom daisy & olive bouquet!
    uv_stem = (0.762, 0.250, 0.806, 0.310)
    # 1. Ten slender olive-green stems + arching lanceolate olive leaves bursting out of the glass vase neck
    for k in range(10):
        a = TAU * k / 10.0 + 0.18
        ca, sa = math.cos(a), math.sin(a)
        r_tip = 0.095 + 0.030 * (k % 3)
        y_tip = 0.945 + 0.055 * ((k + 1) % 3)
        # Stem descending into clear glass vase
        if k % 2 == 0:
            bar_uv(m, (vx + 0.012 * ca, 0.768, vz + 0.012 * sa), (vx + 0.048 * ca, 0.960, vz + 0.048 * sa),
                   0.005, 0.005, uv_stem, 'bistro_floral_bouquet:foliage')
        # Tapered arching double-sided olive foliage leaf blade
        tx_v, tz_v = -sa, ca
        p_base = Vector((vx + 0.022 * ca, 0.910, vz + 0.022 * sa))
        p_mid  = Vector((vx + r_tip * 0.56 * ca, 0.5 * (0.910 + y_tip) + 0.022, vz + r_tip * 0.56 * sa))
        p_end  = Vector((vx + r_tip * ca, y_tip, vz + r_tip * sa))
        w_l = 0.022
        l_l = p_mid + Vector((tx_v * w_l, 0.0, tz_v * w_l))
        l_r = p_mid - Vector((tx_v * w_l, 0.0, tz_v * w_l))
        u0s, v0s, u1s, v1s = uv_stem
        for flip_n in (1.0, -1.0):
            vb = m.vert(p_base); vl = m.vert(l_l); ve = m.vert(p_end); vr = m.vert(l_r)
            m.face([vb, vl, ve, vr], [(0.5 * (u0s + u1s), v0s), (u0s, 0.5 * (v0s + v1s)), (0.5 * (u0s + u1s), v1s), (u1s, 0.5 * (v0s + v1s))],
                   'bistro_floral_bouquet:foliage')
            m.orient_cap(len(m.f) - 1, (ca * 0.3 * flip_n, flip_n, sa * 0.3 * flip_n))

    # 2. Eleven individually angled, gently cupped golden-yellow daisy flowerheads with EXACT planar blossom UVs!
    #    Centers directly sample the 3 crisp yellow daisies in `ferry_bistro_set_albedo.png` BR-right (ZERO pinwheel stretch!).
    daisy_uvs = [(0.8711, 0.4429), (0.8711, 0.2241), (0.9258, 0.1831)]
    blooms = [
        ( 0.000, 1.078,  0.005, 0.044, ( 0.06, 1.00,  0.05)),
        ( 0.058, 1.042,  0.036, 0.042, ( 0.54, 0.78,  0.32)),
        (-0.056, 1.048,  0.038, 0.042, (-0.52, 0.78,  0.34)),
        ( 0.044, 1.032, -0.056, 0.042, ( 0.44, 0.74, -0.52)),
        (-0.048, 1.028, -0.052, 0.040, (-0.46, 0.74, -0.48)),
        ( 0.092, 0.985, -0.012, 0.038, ( 0.85, 0.52, -0.10)),
        (-0.088, 0.990, -0.010, 0.038, (-0.84, 0.54, -0.08)),
        ( 0.010, 0.992,  0.088, 0.040, ( 0.10, 0.52,  0.85)),
        (-0.012, 0.978, -0.086, 0.038, (-0.12, 0.48, -0.87)),
        ( 0.064, 0.952,  0.068, 0.036, ( 0.65, 0.42,  0.64)),
        (-0.062, 0.955,  0.066, 0.036, (-0.64, 0.42,  0.65)),
    ]
    for bi, (ox, by, oz, r_b, ax_dir) in enumerate(blooms):
        uc, vc = daisy_uvs[bi % len(daisy_uvs)]
        ru_d, rv_d = 0.024, 0.021
        n_d = Vector(ax_dir).normalized()
        ref = Vector((1, 0, 0)) if abs(n_d.x) < 0.8 else Vector((0, 0, 1))
        t1 = n_d.cross(ref).normalized()
        t2 = n_d.cross(t1).normalized()
        ctr = Vector((vx + ox, by, vz + oz))
        # Short green stem connecting vase core to flower calyx
        bar_uv(m, (vx + ox * 0.25, 0.900, vz + oz * 0.25), ctr - n_d * 0.008, 0.0045, 0.0045, uv_stem, 'bistro_floral_bouquet:foliage')
        # Double-sided gently cupped 10-sided planar-UV daisy rosette
        sides_d = 10
        for s_face in (1.0, -1.0):
            c_pt = ctr + n_d * (0.004 * s_face)
            cv = m.vert(c_pt)
            ring = []
            for s in range(sides_d):
                ang = TAU * s / sides_d
                ca, sa = math.cos(ang), math.sin(ang)
                # Subtle petal cup rising +7 mm toward outer rim along flower normal
                p_r = ctr + (t1 * ca + t2 * sa) * r_b + n_d * (0.007 + 0.003 * s_face)
                ring.append((m.vert(p_r), (uc + ru_d * ca, vc + rv_d * sa)))
            for s in range(sides_d):
                ns = (s + 1) % sides_d
                v1, uv1 = ring[s]
                v2, uv2 = ring[ns]
                m.face([cv, v1, v2], [(uc, vc), uv1, uv2], 'bistro_floral_bouquet:foliage')
                m.orient_cap(len(m.f) - 1, n_d * s_face)

    # 3. Two Tiny Glazed White Porcelain Espresso Cups on Saucers with Crema (`y = 0.748..0.818 m`)
    for (ex, ez, handle_ang) in [(tx + 0.18, tz - 0.16, 0.55), (tx - 0.16, tz + 0.18, 3.65)]:
        saucer_prof = [(0.036, 0.000), (0.062, 0.011), (0.060, 0.014), (0.034, 0.006)]
        lathe_uv(m, saucer_prof, 12, uv_porcelain, 'bistro_carrara_marble:stone', at=(ex, 0.748, ez), caps=(True, True))
        cup_prof = [(0.024, 0.006), (0.033, 0.056), (0.035, 0.064), (0.031, 0.064), (0.025, 0.050)]
        lathe_uv(m, cup_prof, 12, uv_porcelain, 'bistro_carrara_marble:stone', at=(ex, 0.748, ez), caps=(False, False))
        # Rich espresso crema surface inside cup
        lathe_uv(m, [(0.030, 0.054), (0.030, 0.056)], 10, uv_crema, 'bistro_carrara_marble:stone', at=(ex, 0.748, ez), caps=(False, True))
        # Tiny porcelain handle loop
        ca, sa = math.cos(handle_ang), math.sin(handle_ang)
        h_pts = [
            (ex + 0.033 * ca, 0.748 + 0.054, ez + 0.033 * sa),
            (ex + 0.050 * ca, 0.748 + 0.048, ez + 0.050 * sa),
            (ex + 0.048 * ca, 0.748 + 0.028, ez + 0.048 * sa),
            (ex + 0.029 * ca, 0.748 + 0.024, ez + 0.029 * sa),
        ]
        sweep_uv(m, h_pts, [0.0045], 5, uv_porcelain, 'bistro_carrara_marble:stone', caps=False)

    # 4. Two Sculpted Parisian Woven French Rattan Bistro Chairs placed cleanly on the `+X` flanks of the
    #    table (`x_min >= +0.32`, `>62 cm` clear of the `-X` A-frame chalkboard at `x = -0.62`, ZERO clipping
    #    or visual crowding from either left or right nave camera angles!).
    _build_parisian_rattan_chair(m, tx + 0.16, tz + 0.42, -162.0, uv_rattan, uv_oak)
    _build_parisian_rattan_chair(m, tx + 0.16, tz - 0.40, 18.0, uv_rattan, uv_oak)

    # 5. Companion Standing Wooden A-Frame Chalkboard Menu Sign offset cleanly on `-X` flank (`x = -0.62, z = +0.10`, yaw `+12 deg`)
    _build_bistro_aframe_sign(m, -0.62, 0.10, 12.0, uv_chalk, uv_oak, uv_brass, uv_iron)

    return {
        'front': '-Z (faces into Great Nave walking spine; strictly clear of v in [-24.4, -18.6])',
        'widthM': 1.55,
        'depthM': 1.32,
        'heightM': 1.10,
    }


# ============================================================================ Blender plumbing, Cycles AO bake & GLB export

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


def to_object(m, kind):
    """Build Blender mesh with explicit UV0 `atlas`, smooth normals, sharp angle split, and semantic material slots.
    glTF (x, y, z) -> Blender (x, -z, y)."""
    me = bpy.data.meshes.new(kind)
    verts = [(p.x, -p.z, p.y) for p in m.v]
    me.from_pydata(verts, [], [list(f) for f in m.f])
    me.update()
    assert len(me.polygons) == len(m.f), f'{kind}: polygon count mismatch {len(me.polygons)} vs {len(m.f)}'

    uvl = me.uv_layers.new(name='atlas')
    me.uv_layers.active = uvl
    for pi, poly in enumerate(me.polygons):
        fuv = m.uvs[pi]
        assert len(poly.loop_indices) == len(fuv)
        for li, uv in zip(poly.loop_indices, fuv):
            u, v = uv
            assert math.isfinite(u) and math.isfinite(v) and abs(u) < 65504.0 and abs(v) < 65504.0, f'{kind}: non-finite UV {(u, v)}'
            uvl.data[li].uv = (u, v)

    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if hasattr(me, 'set_sharp_from_angle'):
        me.set_sharp_from_angle(angle=SHARP_ANGLE)

    obj = bpy.data.objects.new(kind, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bake_geom_ao(obj, res_ao=AO_BAKE_PX, ground_z=0.0, ao_dist=0.45):
    """Bake smooth Cycles geometric ambient occlusion at `res_ao` and upsample cleanly to 4K."""
    sc = bpy.context.scene
    me = obj.data
    gm = bpy.data.meshes.new('_ground')
    gm.from_pydata([(-20.0, -20.0, ground_z), (20.0, -20.0, ground_z),
                    (20.0, 20.0, ground_z), (-20.0, 20.0, ground_z)], [], [[0, 1, 2, 3]])
    go = bpy.data.objects.new('_ground', gm)
    sc.collection.objects.link(go)

    mat = bpy.data.materials.new('_ao_bake')
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    em = N.new('ShaderNodeEmission')
    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 12
    ao.inputs['Distance'].default_value = ao_dist
    L.new(ao.outputs['AO'], em.inputs['Color'])
    L.new(em.outputs[0], out.inputs[0])

    tex = N.new('ShaderNodeTexImage')
    img = bpy.data.images.new('_ao_target', res_ao, res_ao, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    tex.image = img
    N.active = tex

    me.materials.clear()
    me.materials.append(mat)
    select_only(obj)
    sc.cycles.samples = 12
    sc.render.bake.margin = 8
    sc.render.bake.margin_type = 'EXTEND'
    sc.render.bake.use_clear = True
    bpy.ops.object.bake(type='EMIT', margin=8, margin_type='EXTEND', use_clear=True)

    px = np.empty(res_ao * res_ao * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    ao_arr = np.clip(px.reshape(res_ao, res_ao, 4)[:, :, 0].copy(), 0.20, 1.0)

    bpy.data.objects.remove(go, do_unlink=True)
    bpy.data.meshes.remove(gm)
    me.materials.clear()
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)

    # Note: because multiple faces share material atlas tiles (e.g. rafters, posts), tiled UV regions
    # overlap during baking; therefore blend Cycles AO conservatively (keeps subtle realistic contact shading
    # without dark cross-bleeding on shared tiles) — full strength only on unique-UV hero assets!
    return ao_arr


def save_jpeg(rgb, path, encode, quality=JPEG_QUALITY):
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


def apply_materials(obj, kind, face_mats, maps):
    """Assign explicit semantic glTF material slots sharing ONE 4K PBR texture triple."""
    me = obj.data
    specs = SEMANTIC_MATS[kind]
    name_to_slot = {sp['name']: i for i, sp in enumerate(specs)}
    for fm in set(face_mats):
        assert fm in name_to_slot, f'{kind}: face mat {fm!r} not in SEMANTIC_MATS'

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
        # Connect Blue -> Metallic on all slots during Blender export so Blender deduplicates the
        # ORM texture into exactly 1 shared 4K JPEG (3 images total); post-export GLB patcher
        # explicitly sets `metallicFactor = 0.0` on dielectrics and `1.0` on bare-metal/iron slots!
        nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.uv_map = 'atlas'
        nt.links.new(tn.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

        if sp.get('emissive'):
            bsdf.inputs['Emission Color'].default_value = (*sp['emissive'], 1.0)
            bsdf.inputs['Emission Strength'].default_value = 1.0
        if sp.get('alpha_blend') is not None:
            bsdf.inputs['Alpha'].default_value = float(sp['alpha_blend'])

        me.materials.append(mat)

    idx = [name_to_slot[fm] for fm in face_mats]
    me.polygons.foreach_set('material_index', idx)
    return [sp['name'] for sp in specs]


def postprocess_glb(path, kind):
    """Canonicalize triangle index order for deterministic hashing AND explicitly enforce glTF PBR
    `metallicFactor = 1.0` on ORM-driven bare metals/iron and `metallicFactor = 0.0` on dielectrics
    (per Docs/ASSET-PBR-UV-SHADERS.md) while keeping strictly 3 shared 4096x4096 baseline JPEGs."""
    with open(path, 'rb') as f:
        raw = f.read()
    magic, ver, length = struct.unpack_from('<4sII', raw, 0)
    assert magic == b'glTF' and ver == 2 and length == len(raw)

    # Parse JSON & BIN chunks
    jlen, jtype = struct.unpack_from('<I4s', raw, 12)
    assert jtype == b'JSON'
    gj = json.loads(raw[20:20 + jlen].decode('utf-8'))
    bin_off = 20 + jlen
    blen, btype = struct.unpack_from('<I4s', raw, bin_off)
    assert btype == b'BIN\x00'
    blob = bytearray(raw[bin_off + 8:bin_off + 8 + blen])

    # 1. Canonicalize triangle index ordering
    for mesh in gj['meshes']:
        for prim in mesh['primitives']:
            acc = gj['accessors'][prim['indices']]
            view = gj['bufferViews'][acc['bufferView']]
            fmt = {5121: 'B', 5123: 'H', 5125: 'I'}[acc['componentType']]
            start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
            n = acc['count']
            idx = list(struct.unpack_from(f'<{n}{fmt}', blob, start))
            tris = []
            for t in range(0, n, 3):
                a = idx[t:t + 3]
                k = a.index(min(a))
                tris.append(tuple(a[k:] + a[:k]))
            tris.sort()
            struct.pack_into(f'<{n}{fmt}', blob, start, *[i for t in tris for i in t])

    # 2. Enforce exact glTF metallicFactor / roughnessFactor / alphaMode rules per Docs/ASSET-PBR-UV-SHADERS.md
    metal_by_name = {sp['name']: bool(sp['is_metal']) for sp in SEMANTIC_MATS[kind]}
    alpha_by_name = {sp['name']: sp.get('alpha_blend') for sp in SEMANTIC_MATS[kind]}
    for mat in gj.get('materials', []):
        pbr = mat.setdefault('pbrMetallicRoughness', {})
        mname = mat.get('name', '')
        pbr['metallicFactor'] = 1.0 if metal_by_name.get(mname, False) else 0.0
        pbr['roughnessFactor'] = 1.0
        ab = alpha_by_name.get(mname)
        if ab is not None:
            mat['alphaMode'] = 'BLEND'
            pbr['baseColorFactor'] = [0.85, 0.92, 0.96, float(ab)]

    # Re-pack 4-byte aligned GLB
    jbytes = json.dumps(gj, separators=(',', ':')).encode('utf-8')
    jpad = (-len(jbytes)) % 4
    jbytes += b' ' * jpad
    bpad = (-len(blob)) % 4
    if bpad:
        blob.extend(b'\x00' * bpad)
    total_len = 12 + 8 + len(jbytes) + 8 + len(blob)
    out = bytearray()
    out.extend(struct.pack('<4sII', b'glTF', 2, total_len))
    out.extend(struct.pack('<I4s', len(jbytes), b'JSON'))
    out.extend(jbytes)
    out.extend(struct.pack('<I4s', len(blob), b'BIN\x00'))
    out.extend(blob)
    with open(path, 'wb') as f:
        f.write(out)


def export_glb(obj, path, kind):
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
    postprocess_glb(path, kind)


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
            attrs = prim['attributes']
            assert 'TEXCOORD_0' in attrs, f'{path}: missing TEXCOORD_0'
            assert 'NORMAL' in attrs, f'{path}: missing NORMAL'
            acc = js['accessors'][attrs['POSITION']]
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
    mats = [mt.get('name') for mt in js.get('materials', [])]
    mat_extras = {mt.get('name'): mt.get('extras', {}) for mt in js.get('materials', [])}
    mat_pbr = {mt.get('name'): mt.get('pbrMetallicRoughness', {}) for mt in js.get('materials', [])}
    return {
        'min': mn,
        'max': mx,
        'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris,
        'materials': mats,
        'materialExtras': mat_extras,
        'materialPbr': mat_pbr,
        'images': images,
    }


KINDS = {
    'ferryGreatSeal': dict(
        build=build_ferry_great_seal,
        atlas=build_atlas_great_seal,
        budget=2200,
        bake_ao=False,  # flat floor medallion uses pure tesserae-grout AO
    ),
    'ferryMarketStall': dict(
        build=build_ferry_market_stall,
        atlas=build_atlas_market_stall,
        budget=5500,
        bake_ao=False,  # shared tile atlas regions -> clean per-texel PBR AO without cross-tile overlap
    ),
    'ferryDeparturesSign': dict(
        build=build_ferry_departures_sign,
        atlas=build_atlas_departures_sign,
        budget=1800,
        bake_ao=False,
    ),
    'ferryBayPatio': dict(
        build=build_ferry_bay_patio,
        atlas=build_atlas_bay_patio,
        budget=5500,
        bake_ao=False,
    ),
    'ferryBronzePlaque': dict(
        build=build_ferry_bronze_plaque,
        atlas=build_atlas_bronze_plaque,
        budget=900,
        bake_ao=False,
    ),
    'ferryGourmetCounter': dict(
        build=build_ferry_gourmet_counter,
        atlas=build_atlas_gourmet_counter,
        budget=5500,
        bake_ao=False,
    ),
    'ferryBistroSet': dict(
        build=build_ferry_bistro_set,
        atlas=build_atlas_bistro_set,
        budget=4500,
        bake_ao=False,
    ),
}


def load_all_masters(pbr_dir, interior_pbr_dir, only=None):
    need = set(only or KINDS)
    masters = {}
    if 'ferryGreatSeal' in need:
        masters['seal'] = load_master_srgb(os.path.join(pbr_dir, 'ca_great_seal_mosaic_albedo.jpg'))
    if need & {'ferryDeparturesSign', 'ferryMarketStall'}:
        masters['signage'] = load_master_srgb(os.path.join(pbr_dir, 'ferry_market_signage_atlas_albedo.jpg'))
    if 'ferryMarketStall' in need:
        masters['goods'] = load_master_srgb(os.path.join(pbr_dir, 'ferry_artisan_goods_atlas_albedo.jpg'))
    if need & {'ferryBayPatio', 'ferryBronzePlaque'}:
        masters['exterior'] = load_master_srgb(os.path.join(pbr_dir, 'ferry_exterior_plaque_and_craft_atlas_albedo.jpg'))
    if 'ferryGourmetCounter' in need:
        masters['gourmet'] = load_master_srgb(os.path.join(interior_pbr_dir, 'ferry_gourmet_counter_albedo.png'))
    if 'ferryBistroSet' in need:
        masters['bistro'] = load_master_srgb(os.path.join(interior_pbr_dir, 'ferry_bistro_set_albedo.png'))
    return masters


def build_kind(kind, masters):
    spec = KINDS[kind]
    reset()
    m = UvMesh()
    extra = spec['build'](m) or {}
    obj = to_object(m, kind)

    alb, rough, metal, ao, nrm = spec['atlas'](masters)
    if spec['bake_ao']:
        ao_g = lanczos3_resize(bake_geom_ao(obj), ATLAS_PX, ATLAS_PX)
        ao = np.clip(ao * (np.float32(0.55) + np.float32(0.45) * ao_g), 0.15, 1.0)
        del ao_g

    orm = np.stack([ao, rough, metal], axis=-1)
    del ao, rough, metal
    gc.collect()

    out_glb = os.path.join(OUT_DIR, f'{kind}-v1.glb')
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tdir:
        maps = {
            'albedo': os.path.join(tdir, f'{kind}-albedo.jpg'),
            'orm': os.path.join(tdir, f'{kind}-orm.jpg'),
            'normal': os.path.join(tdir, f'{kind}-normal.jpg'),
        }
        save_jpeg(alb, maps['albedo'], encode=True, quality=88)
        del alb
        save_jpeg(orm, maps['orm'], encode=False, quality=86)
        del orm
        save_jpeg(nrm, maps['normal'], encode=False, quality=90)
        del nrm
        gc.collect()
        apply_materials(obj, kind, m.mats, maps)
        export_glb(obj, out_glb, kind)

    info = read_glb_info(out_glb)
    data = open(out_glb, 'rb').read()
    expected_mats = [sp['name'] for sp in SEMANTIC_MATS[kind]]
    assert info['materials'] == expected_mats, f'{kind}: materials {info["materials"]} != {expected_mats}'
    for sp in SEMANTIC_MATS[kind]:
        ex = info['materialExtras'].get(sp['name'], {})
        assert ex.get('shaderTag') == sp['shaderTag'], f'{kind} {sp["name"]}: missing/bad shaderTag {ex}'
        assert ex.get('surfaceClass') == sp['surfaceClass'], f'{kind} {sp["name"]}: missing/bad surfaceClass {ex}'
        pbr = info['materialPbr'].get(sp['name'], {})
        want_mf = 1.0 if sp['is_metal'] else 0.0
        assert pbr.get('metallicFactor') == want_mf, f'{kind} {sp["name"]}: metallicFactor {pbr.get("metallicFactor")} != {want_mf}'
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
            'generator': 'procedural Blender 5.3.0 hero model and original 4K PBR texture atlas (CC0-1.0); zero third-party meshes or scraped photos',
            'script': 'scripts/assets/build-ferry-heroes-v1.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'CC0-1.0',
        },
        **extra,
    }
    print(
        f'[ferry-heroes-v1] {kind}: {info["triangles"]}/{spec["budget"]} tris, '
        f'{len(data)} B ({len(data) / 1048576:.2f} MiB), dims {[round(d, 3) for d in info["dims"]]}, '
        f'mats {info["materials"]}, imgs {[(im["size"], im["bytes"]) for im in info["images"]]}'
    )
    return row


# ============================================================================ Studio Critique Renders

def setup_studio_scene():
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 32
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
    bg.inputs['Color'].default_value = (0.78, 0.80, 0.84, 1.0)
    bg.inputs['Strength'].default_value = 1.05

    sun = bpy.data.objects.new('key_sun', bpy.data.lights.new('key_sun', 'SUN'))
    sun.data.energy = 3.0
    sun.data.angle = math.radians(4.0)
    sun.rotation_euler = (math.radians(44), math.radians(12), math.radians(-145))
    sc.collection.objects.link(sun)

    fill = bpy.data.objects.new('fill_sun', bpy.data.lights.new('fill_sun', 'SUN'))
    fill.data.energy = 1.1
    fill.data.angle = math.radians(20.0)
    fill.data.color = (0.88, 0.94, 1.0)
    fill.rotation_euler = (math.radians(58), math.radians(-18), math.radians(40))
    sc.collection.objects.link(fill)

    gm = bpy.data.materials.new('studio_floor')
    gb = next(n for n in gm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    gb.inputs['Base Color'].default_value = (0.62, 0.63, 0.64, 1.0)
    gb.inputs['Roughness'].default_value = 0.90
    me_g = bpy.data.meshes.new('studio_floor')
    me_g.from_pydata([(-25, -25, -0.002), (25, -25, -0.002), (25, 25, -0.002), (-25, 25, -0.002)], [], [[0, 1, 2, 3]])
    og = bpy.data.objects.new('studio_floor', me_g)
    og.data.materials.append(gm)
    sc.collection.objects.link(og)
    return sc


def import_glb(path, keep_emissive=False):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    if not keep_emissive:
        for o in objs:
            for mt in o.data.materials:
                if mt and mt.node_tree:
                    for nd in mt.node_tree.nodes:
                        if nd.type == 'BSDF_PRINCIPLED':
                            nd.inputs['Emission Strength'].default_value = 0.0
    return objs


def shoot_cam(sc, filepath, loc, target, lens=48.0, res=(960, 720), ortho_scale=None):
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
    """Render studio inspection PNGs for all 5 hero GLBs.
    After glTF import into Blender: glTF (x, y, z) -> Blender (x, -z, y),
    so glTF -Z (front) maps to Blender +Y!"""
    os.makedirs(render_dir, exist_ok=True)

    if 'ferryGreatSeal' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryGreatSeal-v1.glb'))
        # Top-down orthographic looking down from +Z with +Y (glTF -Z = South +u) UP -> must read right-side-up!
        shoot_cam(sc, os.path.join(render_dir, '01_great_seal_top.png'),
                  (0.0, -0.001, 8.0), (0.0, 0.0, 0.01), res=(1024, 1024), ortho_scale=5.9)
        # Oblique 2F balcony perspective from North (-u = Blender -Y) looking South (+u = Blender +Y)
        shoot_cam(sc, os.path.join(render_dir, '01_great_seal_oblique.png'),
                  (0.0, -4.6, 3.4), (0.0, 0.2, 0.01), lens=38.0, res=(1024, 768))

    if 'ferryMarketStall' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryMarketStall-v1.glb'))
        # Front straight-on from Great Nave walkway (glTF -Z = Blender +Y)
        shoot_cam(sc, os.path.join(render_dir, '02_market_stall_front.png'),
                  (0.0, 4.6, 1.45), (0.0, 0.0, 1.32), lens=42.0, res=(1200, 820))
        # Hero 3/4 view showing espresso machine, vitrine bread, flowers, chalkboards, blade sign & gate wings
        shoot_cam(sc, os.path.join(render_dir, '02_market_stall_3q.png'),
                  (-2.6, 3.6, 1.68), (0.0, -0.1, 1.25), lens=38.0, res=(1200, 820))

    if 'ferryDeparturesSign' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryDeparturesSign-v1.glb'), keep_emissive=False)
        # Front face (glTF -Z = Blender +Y, facing West into Central Crossing)
        shoot_cam(sc, os.path.join(render_dir, '03_departures_sign_front.png'),
                  (0.0, 4.2, 0.62), (0.0, 0.0, 0.62), res=(1400, 520), ortho_scale=5.1)
        # Back face (glTF +Z = Blender -Y, facing East toward Bay portals)
        shoot_cam(sc, os.path.join(render_dir, '03_departures_sign_back.png'),
                  (0.0, -4.2, 0.62), (0.0, 0.0, 0.62), res=(1400, 520), ortho_scale=5.1)

    if 'ferryBayPatio' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryBayPatio-v1.glb'))
        # Front 3/4 view from East Pier (`corridor5` direction, glTF -Z = Blender +Y)
        shoot_cam(sc, os.path.join(render_dir, '04_bay_patio_3q.png'),
                  (-3.6, 5.2, 1.85), (0.0, 0.4, 1.25), lens=38.0, res=(1200, 820))
        # Close-up of coastal aluminum FERRY PLAZA wayfinding sign & patio heater
        shoot_cam(sc, os.path.join(render_dir, '04_bay_patio_sign_closeup.png'),
                  (-2.14, 3.45, 1.62), (-2.14, 2.14, 1.62), res=(800, 800), ortho_scale=0.95)

    if 'ferryBronzePlaque' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryBronzePlaque-v1.glb'))
        # Straight-on front elevation from Harry Bridges Plaza (glTF -Z = Blender +Y)
        shoot_cam(sc, os.path.join(render_dir, '05_bronze_plaque_front.png'),
                  (0.0, 2.0, 0.43), (0.0, 0.0, 0.43), res=(1024, 800), ortho_scale=1.28)
        # Raking 3/4 close-up to inspect raised bronze lettering normal relief & sandstone rosettes
        shoot_cam(sc, os.path.join(render_dir, '05_bronze_plaque_3q.png'),
                  (-0.85, 1.35, 0.56), (0.0, 0.0, 0.44), lens=50.0, res=(960, 760))

    if 'ferryGourmetCounter' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryGourmetCounter-v1.glb'))
        # Straight-on front elevation from Great Nave walkway (glTF -Z = Blender +Y)
        shoot_cam(sc, os.path.join(render_dir, '06_gourmet_counter_front.png'),
                  (0.0, 4.8, 1.48), (0.0, 0.0, 1.38), lens=42.0, res=(1280, 880))
        # Hero 3/4 angle matching `hero4` perspective (pastry showcase, espresso machine, slats, chalkboard, pantry)
        shoot_cam(sc, os.path.join(render_dir, '06_gourmet_counter_3q.png'),
                  (-2.7, 3.8, 1.72), (0.0, -0.05, 1.28), lens=38.0, res=(1280, 880))

    if 'ferryBistroSet' in kinds:
        sc = setup_studio_scene()
        import_glb(os.path.join(OUT_DIR, 'ferryBistroSet-v1.glb'))
        # Front 3/4 view (marble table, daisy bouquet, espresso cups, rattan chairs, front face of A-frame chalkboard)
        shoot_cam(sc, os.path.join(render_dir, '07_bistro_set_front3q.png'),
                  (-1.15, 2.25, 1.25), (-0.06, 0.0, 0.52), lens=42.0, res=(1120, 820))
        # Rear 3/4 view (verifying BACK face of A-frame chalkboard is ALSO right-side-up & unmirrored!)
        shoot_cam(sc, os.path.join(render_dir, '07_bistro_set_back3q.png'),
                  (-1.05, -2.15, 1.18), (-0.18, 0.0, 0.50), lens=42.0, res=(1120, 820))

    print(f'[ferry-heroes-v1] studio critique renders written to {render_dir}')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    render_dir = None
    pbr_dir = DEFAULT_PBR_DIR
    interior_pbr_dir = DEFAULT_INTERIOR_PBR_DIR
    if '--renders' in argv:
        i = argv.index('--renders')
        render_dir = argv[i + 1]
        del argv[i:i + 2]
    if '--pbr-dir' in argv:
        i = argv.index('--pbr-dir')
        pbr_dir = argv[i + 1]
        del argv[i:i + 2]
    if '--interior-pbr-dir' in argv:
        i = argv.index('--interior-pbr-dir')
        interior_pbr_dir = argv[i + 1]
        del argv[i:i + 2]
    no_build = '--no-build' in argv
    argv = [a for a in argv if not a.startswith('--')]
    only = argv or list(KINDS)

    # Load existing embarcadero-props-v1.provenance.json and PRESERVE existing entries untouched!
    assert os.path.isfile(OUT_PROV), f'existing provenance missing: {OUT_PROV}'
    prov = json.load(open(OUT_PROV))
    assets = prov.setdefault('assets', {})

    if not no_build:
        masters = load_all_masters(pbr_dir, interior_pbr_dir, only=only)
        for kind in only:
            assets[kind] = build_kind(kind, masters)

        # Preserve all existing dimensionSources and append new ones without duplicating IDs
        existing_sources = prov.get('dimensionSources', [])
        existing_ids = {s.get('id') for s in existing_sources}
        for s in HERO_SOURCES:
            if s['id'] not in existing_ids:
                existing_sources.append(s)
        prov['dimensionSources'] = existing_sources

        # Preserve all existing materialNames and merge new ones
        mat_names = prov.get('materialNames', {})
        for k, v in MATERIAL_DESCRIPTIONS.items():
            mat_names[k] = v
        prov['materialNames'] = mat_names
        prov['assets'] = {k: assets[k] for k in sorted(assets)}

        with open(OUT_PROV, 'w') as fh:
            json.dump(prov, fh, indent=2)
            fh.write('\n')
        print(f'[ferry-heroes-v1] updated {OUT_PROV} ({len(prov["assets"])} assets total)')

    if render_dir:
        render_critique_sheets(render_dir, [k for k in only if os.path.exists(os.path.join(OUT_DIR, f'{k}-v1.glb'))])


if __name__ == '__main__':
    main()

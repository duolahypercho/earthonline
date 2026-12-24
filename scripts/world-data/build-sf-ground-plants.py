"""Build the ground plants' species table (eo-props `ground_plants`, stage V8).

Writes native/eo-props/data/sf-ground-plants-v1.json and its NOTICE: one
parameter set per plant the street's ground grows (tree basins, kerb planting
strips, pavement joints, walls), each value a range the seeded plant generator
(native/eo-props/src/ground_plants/generator.rs) draws from per variant.

Sources:

* the SF Plant Finder export (DataSF vmnk-skih, San_Francisco_Plant_Finder_Data.csv,
  PDDL 1.0; downloaded with the owner's approval on 2026-11-28, digest pinned
  below): plant type, bloom time, flower colour, size at maturity and the
  Sidewalk Landscaping Plants flag of the sidewalk species it lists;
* published descriptions read for this table (URLs per value in `sources`):
  UC IPM weed gallery, Ohio State weed guide, Calscape, Cal-IPC, Wikipedia;
* where no source gave a value, an INFERRED one (listed per species in
  `inferred`), chosen from the approved reference photographs of the
  critic library (cards veg-kerb-weeds, veg-ivy-walls, veg-front-gardens).

Every colour is sRGB 0-255 of the organ's albedo in daylight (INFERRED from
the reference photographs unless a source is named: a word such as "yellow"
is the cited fact, the triple its rendering). The leaves' blue stays at about
0.55-0.8 of their green (sRGB), as the critic library's sunlit-foliage bands
put it (eo-photoref bands.json); greens with blue at a third of green drew lime.
Lengths are metres.

Python standard library only. Deterministic: sorted keys, no timestamps.

  python3 scripts/world-data/build-sf-ground-plants.py --plant-finder FILE
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native/eo-props/data"
VERSION = "sf-ground-plants-v1"
PLANT_FINDER_SHA256 = "ed79628c7c3f3154986607601b9df0a6d763837d6c427ea4fdcf3e5eb815f15b"
PLANT_FINDER = {
    "dataset": "vmnk-skih",
    "name": "San Francisco Plant Finder",
    "url": "https://data.sfgov.org/d/vmnk-skih",
    "licence": "PDDL-1.0",
    "retrieved": "2026-11-28T23:03:57Z",
}

W = "https://en.wikipedia.org/wiki/"
IPM = "https://ipm.ucanr.edu/PMG/WEEDS/"


def src(fields, url, note=""):
    return {"fields": fields, "url": url, "note": note}


# The plants. `variants`: the generator's pool (eo-props ground_plants::POOL unless
# given); `cell_m`: the lattice the variant colouring uses (divides the props' 32 m
# fine cell, so one lattice cell is in one fine cell). `flower`: null for a plant drawn
# without flowers.
SPECIES = [
    {
        "id": "oxalis",
        "latin": "Oxalis pes-caprae",
        "common": "Bermuda buttercup",
        "form": "trifoliate",
        "uses": ["basin"],
        "height_m": [0.05, 0.18],
        "spread_m": [0.18, 0.42],
        "stems": [1, 1],
        "leaves": [28, 50],
        "leaf_len_m": [0.012, 0.022],
        "leaf_wid_m": [0.016, 0.028],
        "leaf_shape": "obcordate",
        "leaf_srgb": [[90, 130, 70], [100, 140, 78], [82, 120, 64]],
        "stem_srgb": [104, 126, 58],
        "flower": {"kind": "cup", "count": [1, 4], "florets": [3, 9], "size_m": [0.018, 0.025], "scape_m": [0.1, 0.28],
                   "petals": 5, "srgb": [[238, 202, 32], [242, 214, 58]], "bloom_months": [1, 2, 3, 4], "peak_months": [2, 3]},
        "lean_deg": 10,
        "cell_m": 0.25,
        "sources": [
            src(["flower.petals", "flower.srgb"], W + "Oxalis_pes-caprae", "five petals, yellow"),
            src(["form", "uses"], "https://www.cal-ipc.org/plants/profile/oxalis-pes-caprae-profile/", "low-growing perennial from bulbs; urban areas, gardens, turf"),
            src(["flower.bloom_months"], "", "the stage brief (yellow flowers January to April, leaves all year); no fetched source gave months"),
        ],
        "inferred": ["height_m", "spread_m", "leaves", "leaf_len_m", "leaf_wid_m", "flower.count", "flower.florets", "flower.size_m", "flower.scape_m", "leaf_srgb"],
    },
    {
        "id": "dandelion",
        "latin": "Taraxacum officinale",
        "common": "dandelion",
        "form": "rosette",
        "uses": ["basin", "crack"],
        "height_m": [0.03, 0.12],
        "spread_m": [0.1, 0.4],
        "stems": [1, 1],
        "leaves": [6, 16],
        "leaf_len_m": [0.05, 0.22],
        "leaf_wid_m": [0.012, 0.05],
        "leaf_shape": "runcinate",
        "leaf_srgb": [[66, 100, 52], [76, 108, 58], [60, 90, 48]],
        "stem_srgb": [120, 130, 70],
        "flower": {"kind": "head", "count": [1, 5], "florets": [40, 100], "size_m": [0.02, 0.035], "scape_m": [0.075, 0.3],
                   "petals": 0, "srgb": [[244, 196, 20], [240, 186, 18]], "bloom_months": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "peak_months": [3, 4, 5]},
        "lean_deg": 8,
        "cell_m": 0.4,
        "sources": [
            src(["leaf_len_m", "leaf_wid_m", "leaf_shape", "flower.florets"], W + "Taraxacum_officinale", "leaves 5-45 cm x 1-10 cm, lobed and toothed; 40-100 florets"),
            src(["flower.scape_m", "flower.size_m", "flower.srgb", "flower.bloom_months"], IPM + "dandelion.html", "heads 2-3.5 cm on 3-12 in stalks; bright yellow; nearly year-round in mild climates"),
        ],
        "inferred": ["height_m", "spread_m", "leaves", "flower.count", "flower.peak_months", "leaf_srgb"],
        "note": "leaf lengths capped at 22 cm (the cited range reaches 45 cm in lawns; kerb and basin plants are smaller)",
    },
    {
        "id": "plantain",
        "latin": "Plantago major / Plantago lanceolata",
        "common": "broadleaf and buckhorn plantain",
        "form": "rosette",
        "uses": ["basin", "crack"],
        "height_m": [0.02, 0.1],
        "spread_m": [0.1, 0.3],
        "stems": [1, 1],
        "leaves": [5, 14],
        "leaf_len_m": [0.05, 0.2],
        "leaf_wid_m": [0.015, 0.07],
        "leaf_shape": "ribbed",
        "leaf_srgb": [[70, 100, 56], [80, 108, 62], [62, 92, 50]],
        "stem_srgb": [112, 118, 72],
        "flower": {"kind": "spike", "count": [1, 6], "florets": [20, 40], "size_m": [0.02, 0.08], "scape_m": [0.08, 0.35],
                   "petals": 0, "srgb": [[124, 114, 72], [132, 120, 80]], "bloom_months": [4, 5, 6, 7, 8, 9], "peak_months": [5, 6, 7]},
        "lean_deg": 8,
        "cell_m": 0.4,
        "sources": [
            src(["leaf_len_m", "leaf_wid_m", "spread_m"], W + "Plantago_major", "leaves 3-18 cm x 2-11 cm; rosette 15-30 cm"),
            src(["flower.size_m", "flower.srgb", "flower.bloom_months"], IPM + "broadleaf_plantain.html", "spikes 3-20 cm, greenish-brown; Apr-Sep"),
            src(["leaf_len_m", "flower.scape_m"], IPM + "buckhorn_plantain.html", "leaves 8-25 cm; spikes 2-8 cm on stalks to 2.5 ft; Apr-Aug"),
        ],
        "inferred": ["height_m", "leaves", "flower.count", "flower.florets", "leaf_srgb"],
        "note": "even variants the broad oval P. major, odd the narrow ribbed P. lanceolata",
    },
    {
        "id": "poa",
        "latin": "Poa annua",
        "common": "annual bluegrass",
        "form": "tuft",
        "uses": ["basin", "crack"],
        "height_m": [0.05, 0.2],
        "spread_m": [0.08, 0.22],
        "stems": [1, 1],
        "leaves": [34, 70],
        "leaf_len_m": [0.04, 0.16],
        "leaf_wid_m": [0.002, 0.004],
        "leaf_shape": "linear",
        "leaf_srgb": [[86, 116, 62], [76, 106, 56], [96, 122, 68]],
        "stem_srgb": [128, 136, 82],
        "flower": {"kind": "panicle", "count": [2, 10], "florets": [8, 16], "size_m": [0.05, 0.075], "scape_m": [0.05, 0.2],
                   "petals": 0, "srgb": [[176, 180, 128], [164, 172, 120]], "bloom_months": [12, 1, 2, 3, 4, 5, 6, 7], "peak_months": [2, 3, 4]},
        "lean_deg": 12,
        "cell_m": 0.2,
        "sources": [
            src(["height_m", "form", "flower.bloom_months"], IPM + "annual_bluegrass.html", "3-12 in, low dense clumps; mostly Dec-Jul"),
            src(["flower.size_m"], W + "Poa_annua", "panicle 5-7.5 cm, triangular"),
        ],
        "inferred": ["spread_m", "leaves", "leaf_len_m", "leaf_wid_m", "flower.count", "flower.florets", "leaf_srgb", "flower.peak_months"],
    },
    {
        "id": "moss",
        "latin": "Bryum argenteum / Ceratodon purpureus",
        "common": "silvery thread moss, fire moss",
        "form": "cushion",
        "uses": ["crack"],
        "height_m": [0.005, 0.015],
        "spread_m": [0.04, 0.16],
        "stems": [1, 1],
        "leaves": [60, 140],
        "leaf_len_m": [0.004, 0.009],
        "leaf_wid_m": [0.001, 0.002],
        "leaf_shape": "linear",
        "leaf_srgb": [[132, 146, 98], [104, 116, 58], [122, 104, 56]],
        "stem_srgb": [96, 96, 60],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 0.25,
        "sources": [
            src(["height_m", "leaf_srgb"], W + "Bryum_argenteum", "stems 5-15 mm; silvery-green; paving gaps, asphalt, concrete"),
            src(["leaf_srgb"], W + "Ceratodon_purpureus", "yellow-green to red; sidewalk cracks"),
        ],
        "inferred": ["spread_m", "leaves", "leaf_len_m", "leaf_wid_m"],
        "note": "leaf_len_m is a drawn shoot (many leaves of 1 mm), not one leaf",
    },
    {
        "id": "litter",
        "latin": "-",
        "common": "fallen leaves",
        "form": "litter",
        "uses": ["basin", "bed"],
        "height_m": [0.004, 0.02],
        "spread_m": [0.25, 0.55],
        "stems": [1, 1],
        "leaves": [6, 22],
        "leaf_len_m": [0.03, 0.09],
        "leaf_wid_m": [0.02, 0.06],
        "leaf_shape": "ovate",
        "leaf_srgb": [[110, 88, 62], [94, 76, 56], [126, 106, 80], [82, 70, 54]],
        "stem_srgb": [90, 70, 50],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 0.5,
        "sources": [],
        "inferred": ["height_m", "spread_m", "leaves", "leaf_len_m", "leaf_wid_m", "leaf_srgb"],
        "note": "the street trees' dry leaves lying in the basins (veg-kerb-weeds photographs)",
    },
    {
        "id": "alyssum",
        "latin": "Lobularia maritima",
        "common": "sweet alyssum",
        "form": "mat",
        "uses": ["crack", "kerb"],
        "height_m": [0.05, 0.2],
        "spread_m": [0.12, 0.3],
        "stems": [8, 18],
        "leaves": [4, 9],
        "leaf_len_m": [0.01, 0.04],
        "leaf_wid_m": [0.003, 0.005],
        "leaf_shape": "linear",
        "leaf_srgb": [[88, 112, 66], [96, 120, 72]],
        "stem_srgb": [104, 116, 70],
        "flower": {"kind": "cluster", "count": [6, 16], "florets": [10, 24], "size_m": [0.004, 0.006], "scape_m": [0.0, 0.0],
                   "petals": 4, "srgb": [[240, 238, 228], [236, 234, 224], [176, 128, 196]], "bloom_months": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "peak_months": [3, 4, 5, 6, 9, 10]},
        "lean_deg": 6,
        "cell_m": 0.4,
        "sources": [
            src(["height_m", "spread_m", "leaf_len_m", "leaf_wid_m", "flower.size_m", "flower.petals", "flower.srgb", "flower.bloom_months"], W + "Lobularia_maritima",
                "5-30 cm tall, 20-30 cm wide; leaves 1-4 cm x 3-5 mm; flowers 5 mm, 4 petals, white; year-round without frost; walls, waste ground"),
        ],
        "inferred": ["stems", "leaves", "flower.count", "flower.florets", "leaf_srgb", "flower.peak_months"],
    },
    {
        "id": "sowthistle",
        "latin": "Sonchus oleraceus",
        "common": "common sow-thistle",
        "form": "upright",
        "uses": ["crack"],
        "height_m": [0.15, 0.8],
        "spread_m": [0.15, 0.4],
        "stems": [1, 3],
        "leaves": [4, 9],
        "leaf_len_m": [0.06, 0.22],
        "leaf_wid_m": [0.02, 0.06],
        "leaf_shape": "runcinate",
        "leaf_srgb": [[92, 116, 80], [102, 124, 88]],
        "stem_srgb": [112, 132, 82],
        "flower": {"kind": "head", "count": [3, 10], "florets": [80, 200], "size_m": [0.015, 0.025], "scape_m": [0.02, 0.06],
                   "petals": 0, "srgb": [[238, 208, 66], [232, 200, 60]], "bloom_months": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "peak_months": [3, 4, 5, 6, 7]},
        "lean_deg": 10,
        "cell_m": 0.4,
        "sources": [
            src(["height_m", "leaf_shape", "form"], W + "Sonchus_oleraceus", "30-100 cm; annual, upright hollow stem; runcinate leaves"),
            src(["flower.bloom_months"], "https://ucjeps.berkeley.edu/eflora/eflora_display.php?tid=5118", "Jepson eFlora search snippet: flowers all year (page itself not reachable)"),
        ],
        "inferred": ["spread_m", "stems", "leaves", "leaf_len_m", "leaf_wid_m", "flower.count", "flower.florets", "flower.size_m", "flower.scape_m", "leaf_srgb", "flower.peak_months"],
    },
    {
        "id": "agapanthus",
        "latin": "Agapanthus praecox subsp. orientalis",
        "common": "lily of the Nile",
        "form": "strap",
        "uses": ["kerb"],
        "height_m": [0.25, 0.55],
        "spread_m": [0.35, 0.8],
        "stems": [2, 4],
        "leaves": [6, 12],
        "leaf_len_m": [0.2, 0.6],
        "leaf_wid_m": [0.03, 0.05],
        "leaf_shape": "strap",
        "leaf_srgb": [[52, 86, 46], [60, 94, 52], [46, 78, 42]],
        "stem_srgb": [86, 116, 56],
        "flower": {"kind": "umbel", "count": [1, 4], "florets": [30, 70], "size_m": [0.025, 0.045], "scape_m": [0.6, 1.0],
                   "petals": 6, "srgb": [[100, 116, 204], [118, 104, 196], [232, 234, 242]], "bloom_months": [6, 7, 8], "peak_months": [7]},
        "lean_deg": 6,
        "cell_m": 0.5,
        "sources": [
            src(["leaf_len_m", "leaf_wid_m", "leaves", "flower.scape_m", "flower.srgb", "flower.size_m", "flower.bloom_months"], W + "Agapanthus_praecox",
                "orientalis: up to 20 leaves 20-70 cm x 3-5 cm; scapes 0.8-1 m; blue to white; tepals under 50 mm; late spring to summer"),
        ],
        "inferred": ["height_m", "spread_m", "stems", "flower.count", "flower.florets", "leaf_srgb", "flower.peak_months"],
        "note": "`stems` is the clump's fans (shoots), `leaves` per fan; scapes shorter than the cited 0.6 m are left out",
    },
    {
        "id": "salvia",
        "latin": "Salvia leucantha",
        "common": "Mexican bush sage",
        "form": "spikes",
        "uses": ["kerb"],
        "height_m": [0.5, 1.2],
        "spread_m": [0.6, 1.3],
        "stems": [8, 18],
        "leaves": [6, 12],
        "leaf_len_m": [0.05, 0.12],
        "leaf_wid_m": [0.01, 0.02],
        "leaf_shape": "lanceolate",
        "leaf_srgb": [[96, 114, 86], [106, 122, 94]],
        "stem_srgb": [128, 120, 132],
        "flower": {"kind": "spike", "count": [4, 12], "florets": [10, 24], "size_m": [0.12, 0.25], "scape_m": [0.0, 0.0],
                   "petals": 0, "srgb": [[124, 62, 156], [140, 78, 172], [116, 58, 140]], "bloom_months": [7, 8, 9, 10, 11], "peak_months": [9, 10]},
        "lean_deg": 10,
        "cell_m": 0.8,
        "plant_finder_latin": "Salvia leucantha",
        "sources": [
            src(["height_m", "spread_m", "form", "leaf_shape", "flower.srgb"], W + "Salvia_leucantha", "to 1.3 m, 2 m wide; upright stems arching at tips; linear-lanceolate leaves; velvety purple calyx"),
            src(["flower.bloom_months"], "https://www.missouribotanicalgarden.org/PlantFinder/PlantFinderDetails.aspx?taxonid=277622", "search snippet only (page not reachable): late summer to frost"),
        ],
        "inferred": ["stems", "leaves", "leaf_len_m", "leaf_wid_m", "flower.count", "flower.florets", "flower.size_m", "leaf_srgb", "flower.peak_months"],
        "note": "flower.size_m is a spike's length; spreads capped to the kerb strip",
    },
    {
        "id": "rosemary",
        "latin": "Salvia rosmarinus",
        "common": "rosemary",
        "form": "mound",
        "uses": ["kerb"],
        "height_m": [0.35, 1.1],
        "spread_m": [0.6, 1.2],
        "stems": [6, 14],
        "leaves": [40, 80],
        "leaf_len_m": [0.02, 0.04],
        "leaf_wid_m": [0.002, 0.005],
        "leaf_shape": "needle",
        "leaf_srgb": [[58, 78, 58], [68, 88, 66], [54, 72, 54]],
        "stem_srgb": [104, 92, 76],
        "flower": {"kind": "axil", "count": [20, 60], "florets": [2, 3], "size_m": [0.008, 0.012], "scape_m": [0.0, 0.0],
                   "petals": 0, "srgb": [[152, 170, 222], [126, 138, 214], [196, 200, 236]], "bloom_months": [12, 1, 2, 3, 4, 5, 6], "peak_months": [2, 3]},
        "lean_deg": 8,
        "cell_m": 0.8,
        "plant_finder_latin": "Rosmarinus officinalis",
        "sources": [
            src(["leaf_len_m", "leaf_wid_m", "leaf_srgb", "flower.srgb", "flower.florets", "flower.bloom_months"], W + "Rosemary",
                "leaves 2-4 cm x 2-5 mm, needle-like; flowers white, pink, purple, deep blue, 2-3 along branches; spring-summer, Dec-Feb recorded"),
        ],
        "inferred": ["height_m", "spread_m", "stems", "leaves", "flower.count", "flower.size_m", "flower.peak_months"],
        "note": "heights between the prostrate and the upright forms (a kerb strip's clipped mounds); `leaves` per twig",
    },
    {
        "id": "lavender",
        "latin": "Lavandula stoechas / Lavandula dentata",
        "common": "Spanish and French lavender",
        "form": "spikes",
        "uses": ["kerb"],
        "height_m": [0.25, 0.55],
        "spread_m": [0.4, 0.9],
        "stems": [24, 44],
        "leaves": [10, 18],
        "leaf_len_m": [0.01, 0.04],
        "leaf_wid_m": [0.002, 0.005],
        "leaf_shape": "linear",
        "leaf_srgb": [[124, 138, 112], [116, 132, 106], [132, 144, 120]],
        "stem_srgb": [120, 130, 100],
        "flower": {"kind": "lavender", "count": [10, 26], "florets": [12, 24], "size_m": [0.02, 0.05], "scape_m": [0.1, 0.3],
                   "petals": 0, "srgb": [[108, 78, 160], [128, 94, 178], [96, 70, 150]], "bloom_months": [3, 4, 5, 6, 7, 8, 9], "peak_months": [5, 6]},
        "lean_deg": 8,
        "cell_m": 0.5,
        "plant_finder_latin": "Lavandula stoechas 'Willow Vale'",
        "sources": [
            src(["height_m", "leaf_len_m", "flower.scape_m", "flower.size_m", "flower.srgb", "flower.bloom_months"], W + "Lavandula_stoechas",
                "30-100 cm; leaves 1-4 cm; stalks 10-30 cm; spike 2 cm with sterile bracts 10-50 mm; late spring to early summer"),
            src(["leaf_srgb"], W + "Lavandula_dentata", "linear, toothed, gray-green leaves; purple flowers"),
        ],
        "inferred": ["spread_m", "stems", "leaves", "leaf_wid_m", "flower.count", "flower.florets", "flower.peak_months"],
        "note": "even variants carry the stoechas bracts on their spikes",
    },
    {
        "id": "ceanothus",
        "latin": "Ceanothus thyrsiflorus / C. griseus var. horizontalis",
        "common": "California lilac, Carmel creeper",
        "form": "mound",
        "uses": ["kerb"],
        "height_m": [0.4, 1.1],
        "spread_m": [0.8, 1.5],
        "stems": [5, 11],
        "leaves": [24, 44],
        "leaf_len_m": [0.015, 0.04],
        "leaf_wid_m": [0.008, 0.02],
        "leaf_shape": "elliptic",
        "leaf_srgb": [[40, 64, 40], [46, 72, 44], [36, 58, 36]],
        "stem_srgb": [96, 82, 66],
        "flower": {"kind": "panicle", "count": [8, 20], "florets": [16, 34], "size_m": [0.025, 0.06], "scape_m": [0.0, 0.0],
                   "petals": 0, "srgb": [[92, 112, 204], [74, 94, 192], [120, 136, 214]], "bloom_months": [2, 3, 4], "peak_months": [3]},
        "lean_deg": 6,
        "cell_m": 0.8,
        "plant_finder_latin": "Ceanothus griseus horizontalis",
        "sources": [
            src(["leaf_len_m", "leaf_srgb", "flower.srgb"], W + "Ceanothus_thyrsiflorus", "leaves about 4 cm, glossy green; tiny blue flowers in clusters, spring"),
            src(["height_m", "flower.bloom_months"], "https://calscape.org/Ceanothus-'Carmel-Creeper'-(Carmel-Creeper-Ceanothus)", "2-3 ft, prostrate mound; winter to spring"),
        ],
        "inferred": ["spread_m", "stems", "leaves", "leaf_wid_m", "flower.count", "flower.florets", "flower.size_m", "flower.peak_months"],
        "note": "`leaves` per twig; flower.size_m is a panicle's length",
    },
    {
        "id": "valerian",
        "latin": "Centranthus ruber",
        "common": "red valerian",
        "form": "upright",
        "uses": ["kerb", "crack"],
        "height_m": [0.3, 0.8],
        "spread_m": [0.3, 0.6],
        "stems": [6, 16],
        "leaves": [5, 9],
        "leaf_len_m": [0.05, 0.1],
        "leaf_wid_m": [0.015, 0.035],
        "leaf_shape": "lanceolate",
        "leaf_srgb": [[98, 124, 104], [108, 132, 110]],
        "stem_srgb": [116, 136, 112],
        "flower": {"kind": "cyme", "count": [1, 1], "florets": [28, 56], "size_m": [0.05, 0.1], "scape_m": [0.0, 0.0],
                   "petals": 0, "srgb": [[186, 46, 74], [214, 108, 150], [236, 226, 228]], "bloom_months": [4, 5, 6, 7, 8, 9], "peak_months": [5, 6]},
        "lean_deg": 10,
        "cell_m": 0.5,
        "sources": [
            src(["height_m", "form", "leaf_len_m", "flower.srgb", "flower.bloom_months"], W + "Centranthus_ruber",
                "to 80 cm, multi-stemmed; opposite oval or lanceolate leaves 5-10 cm; red, pink or white; early summer into fall; old walls"),
        ],
        "inferred": ["spread_m", "stems", "leaves", "leaf_wid_m", "flower.florets", "flower.size_m", "leaf_srgb", "flower.peak_months"],
        "note": "a cyme is cited at 100+ flowers; drawn with 28-56 larger florets (`florets` is drawn, not botanical); `leaves` is pairs per stem",
    },
    {
        "id": "aeonium",
        "latin": "Aeonium arboreum / Aeonium haworthii",
        "common": "tree aeonium",
        "form": "succulent",
        "uses": ["kerb"],
        "height_m": [0.15, 0.8],
        "spread_m": [0.2, 0.7],
        "stems": [1, 7],
        "leaves": [18, 36],
        "leaf_len_m": [0.03, 0.08],
        "leaf_wid_m": [0.015, 0.03],
        "leaf_shape": "spatulate",
        "leaf_srgb": [[92, 124, 64], [104, 130, 104], [64, 34, 44], [86, 116, 60]],
        "stem_srgb": [120, 110, 96],
        "flower": None,
        "lean_deg": 8,
        "cell_m": 0.4,
        "plant_finder_latin": "Aeonium spp.",
        "sources": [
            src(["form", "height_m", "leaf_srgb"], W + "Aeonium_arboreum", "subshrub, stems 1-3 cm thick, rosettes 10-25 cm; green, often purple"),
            src(["leaf_len_m", "leaf_wid_m", "height_m"], W + "Aeonium_haworthii", "densely branched to 0.6 m; rosettes 6-11 cm; leaves 3-5.5 x 1.5-3 cm"),
        ],
        "inferred": ["spread_m", "stems", "leaves"],
        "note": "drawn without its (spring, monocarpic) panicles",
    },
    {
        "id": "ivy",
        "latin": "Hedera helix / Hedera canariensis",
        "common": "English and Algerian ivy",
        "form": "vine",
        "uses": ["ivy"],
        "height_m": [0.7, 2.0],
        "spread_m": [1.6, 3.6],
        "stems": [6, 11],
        "leaves": [100, 150],
        "leaf_len_m": [0.05, 0.12],
        "leaf_wid_m": [0.05, 0.12],
        "leaf_shape": "palmate",
        "leaf_srgb": [[52, 74, 44], [60, 84, 50], [74, 98, 58]],
        "stem_srgb": [88, 70, 52],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 1.0,
        "sources": [
            src(["leaf_len_m", "leaf_shape"], W + "Hedera_helix", "juvenile leaves palmately five-lobed, 50-100 mm, petioles 15-20 mm; clinging rootlets"),
            src(["leaf_len_m", "leaf_srgb"], W + "Hedera_canariensis", "leaves 5-20 cm, 1-5 lobes, glossy dark green"),
        ],
        "inferred": ["height_m", "spread_m", "stems", "leaves"],
        "note": "one patch of the juvenile climbing form; `leaves` per square metre; an instance scales it to its wall",
    },
    {
        "id": "bed",
        "latin": "-",
        "common": "planting bed (soil and bark mulch)",
        "form": "bed",
        "uses": ["kerb"],
        "height_m": [0.015, 0.03],
        "spread_m": [1.0, 1.0],
        "stems": [1, 1],
        "leaves": [0, 0],
        "leaf_len_m": [0.0, 0.0],
        "leaf_wid_m": [0.0, 0.0],
        "leaf_shape": "none",
        "leaf_srgb": [[104, 90, 74], [96, 82, 66], [112, 96, 78], [88, 76, 62]],
        "stem_srgb": [70, 58, 46],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 0.5,
        "variants": 4,
        "sources": [],
        "inferred": ["height_m", "leaf_srgb"],
        "note": "not a plant: the soil a kerb strip's plants stand in, a unit square an instance scales to the strip",
    },
    # Vegetative tufts. The city gives mature size classes, not dimensions of
    # individual shoots. The smaller crowns represent plants in maintained beds.
    {
        "id": "red-fescue",
        "latin": "Festuca rubra",
        "plant_finder_latin": "Festuca rubra",
        "common": "red fescue",
        "form": "tuft",
        "uses": ["basin", "kerb", "verge"],
        "height_m": [0.12, 0.28],
        "spread_m": [0.18, 0.36],
        "stems": [1, 1],
        "leaves": [58, 90],
        "leaf_len_m": [0.09, 0.28],
        "leaf_wid_m": [0.001, 0.002],
        "leaf_shape": "linear",
        "leaf_srgb": [[94, 122, 92], [108, 134, 100], [116, 133, 91]],
        "stem_srgb": [142, 147, 102],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 0.25,
        "variants": 8,
        "sources": [src(["form", "height_m"], PLANT_FINDER["url"], "Festuca rubra: SF native, below one foot, sun or part shade, sidewalk planting")],
        "inferred": ["height_m", "spread_m", "leaves", "leaf_len_m", "leaf_wid_m", "leaf_srgb", "stem_srgb"],
    },
    {
        "id": "california-oatgrass",
        "latin": "Danthonia californica",
        "plant_finder_latin": "Danthonia californica",
        "common": "California oatgrass",
        "form": "tuft",
        "uses": ["verge"],
        "height_m": [0.20, 0.40],
        "spread_m": [0.24, 0.48],
        "stems": [1, 1],
        "leaves": [42, 72],
        "leaf_len_m": [0.12, 0.40],
        "leaf_wid_m": [0.002, 0.004],
        "leaf_shape": "linear",
        "leaf_srgb": [[108, 125, 67], [126, 138, 76], [139, 142, 83]],
        "stem_srgb": [158, 149, 91],
        "flower": None,
        "lean_deg": 0,
        "cell_m": 0.4,
        "variants": 8,
        "sources": [
            src(["form"], PLANT_FINDER["url"], "Danthonia californica: SF native grass of sunny grassland and scrub"),
            src(["form", "height_m"], "https://www.calfloranursery.com/plants/danthonia-californica", "dense tufts with stalks to 1.5 ft"),
        ],
        "inferred": ["height_m", "spread_m", "leaves", "leaf_len_m", "leaf_wid_m", "leaf_srgb", "stem_srgb"],
    },
    {
        "id": "white-clover",
        "latin": "Trifolium repens",
        "common": "white clover",
        "form": "trifoliate",
        "uses": ["area"],
        "height_m": [0.05, 0.15],
        "spread_m": [0.1, 0.24],
        "stems": [1, 1],
        "leaves": [26, 34],
        "leaf_len_m": [0.006, 0.012],
        "leaf_wid_m": [0.005, 0.010],
        "leaf_shape": "obovate",
        "leaf_srgb": [[78, 116, 60], [88, 126, 66], [70, 106, 54]],
        "stem_srgb": [104, 128, 70],
        "flower": {"kind": "globe", "count": [1, 2], "florets": [40, 85], "size_m": [0.015, 0.02], "scape_m": [0.07, 0.2],
                   "petals": 0, "srgb": [[232, 230, 218], [226, 206, 200]], "bloom_months": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "peak_months": [4, 5, 6]},
        "lean_deg": 6,
        "cell_m": 0.2,
        "sources": [
            src(["leaf_len_m", "flower.bloom_months", "flower.srgb"], IPM + "white_clover.html", "leaflets 0.6-1.2 cm; white to pale pink, March to December; creeping stems 10-30 cm that root at the nodes"),
            src(["height_m", "leaf_shape", "flower.florets", "flower.scape_m"], "https://u.osu.edu/osuweeds/?p=2858", "petioles 5-20 cm; leaflets obovate to obcordate; 40-85 flowers in a nearly globose head; stalks 3-30 cm"),
            src(["flower.size_m"], W + "Trifolium_repens", "heads generally 1.5-2 cm wide"),
        ],
        "inferred": ["spread_m", "leaves", "leaf_wid_m", "flower.count", "flower.peak_months", "leaf_srgb", "stem_srgb"],
        "note": "leaves and flower stalks kept to the shorter part of the cited ranges, as in turf; the leaflets' pale crescent is not drawn",
    },
]


def plant_finder_rows(path):
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    assert got == PLANT_FINDER_SHA256, f"{path}: sha256 {got} is not the pinned {PLANT_FINDER_SHA256}"
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    return {r["Latin_Name"].strip(): r for r in rows}, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant-finder", required=True, help="San_Francisco_Plant_Finder_Data.csv (DataSF vmnk-skih)")
    a = ap.parse_args()
    rows, digest = plant_finder_rows(a.plant_finder)
    species = []
    for s in SPECIES:
        s = json.loads(json.dumps(s))
        s.setdefault("variants", 12)
        s.setdefault("note", "")
        latin = s.pop("plant_finder_latin", None)
        if latin:
            r = rows[latin]
            s["plant_finder"] = {
                "latin": latin,
                "plant_type": r["Plant_Type"].strip(),
                "bloom_time": r["Bloom_Time"].strip(),
                "flower_color": r["Flower_Color"].strip(),
                "size_at_maturity": r["Size_at_Maturity"].strip(),
                "sidewalk_landscaping": r["Sidewalk_Landscaping_Plants"].strip() == "Yes",
            }
        else:
            s["plant_finder"] = None
        species.append(s)
    doc = {
        "meta": {
            "version": VERSION,
            "generator": "scripts/world-data/build-sf-ground-plants.py",
            "plantFinder": dict(PLANT_FINDER, sha256=digest),
            "units": "lengths m; colours sRGB 0-255; months 1-12",
            "rule": "values cited per species in `sources`; fields in `inferred` are visual estimates, not measurements",
        },
        "species": species,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    body = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    out = OUT / f"{VERSION}.json"
    out.write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    notice = (
        f"{VERSION}.json: the ground plants' species table (eo-props ground_plants).\n"
        f"Generated by scripts/world-data/build-sf-ground-plants.py; do not edit by hand.\n"
        f"sha256 {sha}\n\n"
        "Sources:\n"
        f"- San Francisco Plant Finder (DataSF {PLANT_FINDER['dataset']}, {PLANT_FINDER['url']}), San Francisco Public Utilities\n"
        f"  Commission and partners, licence {PLANT_FINDER['licence']}; file sha256 {digest}, retrieved {PLANT_FINDER['retrieved']}.\n"
        "- Published plant descriptions read for the table (the URL of each value is in its species' `sources`):\n"
        "  UC IPM weed gallery (ipm.ucanr.edu), Ohio State weed guide (u.osu.edu/osuweeds), Calscape (calscape.org), Cal-IPC plant profiles (cal-ipc.org),\n"
        "  California Flora Nursery (calfloranursery.com), Wikipedia. Only facts (sizes, counts, colours, months) are taken; no text or image is reproduced.\n"
        "- Fields listed in a species' `inferred` were estimated for the native grasses or chosen from the approved reference\n"
        "  photographs (cards veg-kerb-weeds, veg-ivy-walls, veg-front-gardens; CC BY 4.0 iNaturalist photographs,\n"
        "  kept outside the repository).\n"
    )
    (OUT / f"{VERSION}.NOTICE.txt").write_text(notice)
    print(f"wrote {out} ({len(species)} species, sha256 {sha})")


if __name__ == "__main__":
    main()

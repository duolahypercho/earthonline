#!/usr/bin/env python3
"""Builds the table behind --measured-leaves:
native/eo-props/src/survey_models/foliage/canopy/measured_table.rs.

    python3 -I scripts/vegetation/build-measured-leaves.py --utd DIR          writes the table
    python3 -I scripts/vegetation/build-measured-leaves.py --utd DIR --check  fails if it differs
    ... --report FILE   also writes what each row used, as JSON

Standard library only. DIR holds two files of the USDA Forest Service Urban Tree
Database (McPherson, van Doorn, Peper 2016, RDS-2016-0005,
https://doi.org/10.2737/RDS-2016-0005; "can be used without additional
permissions or fees"), from the archive named in sf-tree-allometry.json:
TS3_Raw_tree_data.csv and TS6_Growth_coefficients.csv. Every other input is in
the repository. Each input's sha256 is written into the table's header.

One row a survey model: [species row, blade length mm (0: unknown), scale x1000,
leaf area index x100].

- blade: the middle of a published length range of one leaf (a compound leaf:
  one leaflet; a phyllode or needle: itself): `leaf.lengthCm` of
  sf-tree-species-v1.json where it has both ends and the leaf is simple, else
  LEAF_CM below. 0 leaves the kind's guess in measured.rs (FALLBACK_CM).
- leaf area index: one-sided leaf area over the crown's ground circle at the
  median trunk diameter of the species' trees in the DataSF list (sf-tree-sizes;
  the 3 inch planting placeholder left out). Where at least MIN_TREES measured
  trees of the species stand within NEAR of that diameter in TS3 (any region),
  their median. Else the TS6 leaf area equation over the crown equation of
  sf-tree-allometry.json: the species' record in the first region of
  regionOrder, else its genus', else Pinus radiata for a conifer, else the
  median of the NoCalC broadleaf records.
- scale: how much the instance enlarges the 6 m x 10 m model, (2 D/6 + H/10)/3,
  D and H the crown diameter and height at that trunk diameter.

This script also resamples CANVAS_BLADE and CANVAS_COVER of measured.rs from
leaf_shapes.rs (a CPU port of props_leaf_shapes.wgsl `pr_lsh_draw`, one layer,
resolved) and --check fails if they differ by more than 0.001.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANOPY = ROOT / "native/eo-props/src/survey_models/foliage/canopy"
TABLE_RS = CANOPY / "measured_table.rs"
SHAPES_RS = ROOT / "native/eo-props/src/survey_models/leaf_shapes.rs"
INPUTS = {
    "species": ROOT / "native/eo-props/data/sf-tree-species-v1.json",
    "models": ROOT / "native/eo-props/data/survey-models-v1.json.NOTICE.txt",
    "allometry": ROOT / "public/data/sf/sf-tree-allometry.json",
    "sizes": ROOT / "public/data/sf/sf-tree-sizes.json.gz",
}
# The TS3 and TS6 the allometry file names.
UTD = {
    "TS3_Raw_tree_data.csv": "ec5e01dc60fa826f18ca3b3f30aa79bf6e3481f038f30f1dc55cdab095efc663",
    "TS6_Growth_coefficients.csv": "85829e053d29a1ecdc272f7153d9309983a32c1cac3bc51accd022df28806b76",
}
MIN_TREES = 8
NEAR = 0.4

# The same species under another name in the database. FIMI, the database's
# "Ficus thonningii", is Santa Monica's laurel fig (Ficus microcarpa).
SAME = {
    "Platanus x hispanica": "Platanus x acerifolia",
    "Lophostemon confertus": "Tristaniopsis conferta",
    "Corymbia ficifolia": "Eucalyptus ficifolia",
    "Ficus microcarpa": "Ficus thonningii",
}
# Another species that stands in where the database has no record.
STAND_IN = {
    "Cupressus macrocarpa": "Pinus radiata",
    "Hesperocyparis macrocarpa": "Pinus radiata",
    "Tristaniopsis laurina": "Pittosporum undulatum",
}
CONIFERS = {
    "Cupressus", "Hesperocyparis", "Juniperus", "Thuja", "Cedrus", "Sequoia", "Sequoiadendron",
    "Calocedrus", "Chamaecyparis", "Cryptomeria", "Araucaria", "Picea", "Abies", "Pseudotsuga",
    "Podocarpus", "Afrocarpus", "Taxus", "Metasequoia", "Pinus", "Cupressocyparis", "x",
}

# Leaf lengths the species file lacks: (cm low, cm high, source). Lengths are
# facts read from the page named; no text is copied. Among the common species
# these stay on the kind's guess, because no page open to automated reading gave
# a length: Arbutus 'Marina' (only an upper bound), Eriobotrya deflexa, Pyrus
# kawakamii, Lyonothamnus floribundus, Fraxinus uhdei, Schinus molle. The
# scale-leaved cypresses and junipers are left out on purpose: their canvas draws
# cords of 1-5 mm scales, so a leaf length would not size it.
_WP = "https://en.wikipedia.org/wiki/"
_NSW = "https://plantnet.rbgsyd.nsw.gov.au/cgi-bin/NSWfl.pl?page=nswfl&lvl=sp&name="
_NC = "https://plants.ces.ncsu.edu/plants/"
_OSU = "https://landscapeplants.oregonstate.edu/plants/"
_IN = 2.54
LEAF_CM = {
    "Acacia melanoxylon": (4, 16, _WP + "Acacia_melanoxylon"),
    "Maytenus boaria": (2.5, 5, _WP + "Maytenus_boaria"),
    "Callistemon citrinus": (3, 7, _NSW + "Callistemon~citrinus"),
    "Pinus radiata": (8, 15, _WP + "Pinus_radiata"),
    "Melaleuca quinquenervia": (5.5, 12, _WP + "Melaleuca_quinquenervia"),
    "Lagunaria patersonia": (4, 9, _NSW + "Lagunaria~patersonia"),
    "Jacaranda mimosifolia": (1, 1, _WP + "Jacaranda_mimosifolia"),  # leaflet, "little more than 1 cm"
    "Eucalyptus polyanthemos": (5, 11, _WP + "Eucalyptus_polyanthemos"),  # crown leaf
    "Schinus terebinthifolius": (3, 6, _WP + "Schinus_terebinthifolia"),  # leaflet
    "Ceratonia siliqua": (3, 7, _OSU + "ceratonia-siliqua"),  # leaflet
    "Leptospermum scoparium": (0.7, 2, _WP + "Leptospermum_scoparium"),
    "Arbutus unedo": (5, 10, _WP + "Arbutus_unedo"),
    "Pistacia chinensis": (5, 10, _OSU + "pistacia-chinensis"),  # leaflet
    "Syzygium paniculatum": (3, 9, _WP + "Syzygium_paniculatum"),
    "Acer palmatum": (4, 12, _WP + "Acer_palmatum"),
    "Eucalyptus globulus": (15, 30, _WP + "Eucalyptus_globulus"),  # adult leaf
    "Geijera parviflora": (3.5, 18, _WP + "Geijera_parviflora"),
    "Acacia baileyana": (0.5, 0.8, _WP + "Acacia_baileyana"),  # leaflet
    "Rhamnus alaternus": (2, 6, _WP + "Rhamnus_alaternus"),
    "Taxus baccata": (1, 4, _WP + "Taxus_baccata"),
    "Crataegus laevigata": (2, 6, _WP + "Crataegus_laevigata"),
    "Pinus pinea": (10, 20, _WP + "Stone_pine"),
    "Pinus canariensis": (20, 30, _WP + "Pinus_canariensis"),
    "Leptospermum laevigatum": (1.5, 3, _WP + "Leptospermum_laevigatum"),
    "Sequoia sempervirens": (1.5, 2.5, _WP + "Sequoia_sempervirens"),  # shaded and lower shoots
    "Pittosporum tenuifolium": (2, 4, _WP + "Pittosporum_tenuifolium"),
    "Ulmus americana": (7, 20, _WP + "Ulmus_americana"),
    "Populus nigra": (5, 8, _WP + "Populus_nigra"),
    "Photinia fraseri": (3 * _IN, 6 * _IN, _NC + "photinia-x-fraseri/"),
    "Ulmus pumila": (2, 8, _WP + "Ulmus_pumila"),
    "Prunus x yedoensis": (6, 15, _WP + "Prunus_%C3%97_yedoensis"),
    "Melaleuca linariifolia": (1.7, 4.5, _WP + "Melaleuca_linariifolia"),
    "Koelreuteria paniculata": (3, 8, _WP + "Koelreuteria_paniculata"),  # leaflet
    "Platanus racemosa": (15, 20, _OSU + "platanus-racemosa"),
    "Zelkova serrata": (1 * _IN, 3 * _IN, _NC + "zelkova-serrata/"),
    "Podocarpus macrophyllus": (6, 12, _WP + "Podocarpus_macrophyllus"),
    "Liriodendron tulipifera": (12.5, 15, _WP + "Liriodendron_tulipifera"),
    "Corymbia citriodora": (10, 23, _WP + "Corymbia_citriodora"),  # adult leaf
    # the hybrid's parent Robinia pseudoacacia, leaflet
    "Robinia x ambigua": (2.5, 5, _OSU + "robinia-pseudoacacia"),
    "Prunus domestica": (3 * _IN, 6 * _IN, _NC + "prunus-domestica/"),
    "Acacia stenophylla": (15, 40, _WP + "Acacia_stenophylla"),
    "Cupaniopsis anacardioides": (4.5, 19, _WP + "Cupaniopsis_anacardioides"),  # leaflet
    "Cercis canadensis": (5, 13, _WP + "Cercis_canadensis"),
    "Celtis sinensis": (3 * _IN, 6 * _IN, _NC + "celtis-sinensis/"),
    "Quercus suber": (2.5, 10, _WP + "Quercus_suber"),
    "Magnolia doltsopa": (6, 17, _WP + "Magnolia_doltsopa"),
    "Eriobotrya japonica": (10, 25, _WP + "Loquat"),
    "Quercus ilex": (4, 8, _WP + "Quercus_ilex"),
    "Carpinus betulus": (4, 9, _WP + "Carpinus_betulus"),
    "Ligustrum japonicum": (5, 10, _WP + "Ligustrum_japonicum"),
    "Acer x freemanii": (3 * _IN, 6 * _IN, _NC + "acer-x-freemanii/"),
    "x Chitalpa tashkentensis": (10, 13, _WP + "Chitalpa"),
    "Quercus tomentella": (5, 8, _WP + "Quercus_tomentella"),
    "Pittosporum eugenioides": (5, 15, _NSW + "Pittosporum~eugenioides"),
    "Hymenosporum flavum": (8, 16, _NSW + "Hymenosporum~flavum"),
    "Betula pendula": (3, 7, _WP + "Betula_pendula"),
    "Tilia cordata": (3, 8, _WP + "Tilia_cordata"),
    "Koelreuteria bipinnata": (5, 10, _WP + "Koelreuteria_bipinnata"),  # leaflet
    "Aesculus californica": (6, 17, _WP + "Aesculus_californica"),  # leaflet
    "Cedrus deodara": (2.5, 5, _WP + "Cedrus_deodara"),
    "Malus floribunda": (5, 7.5, _OSU + "malus-floribunda"),
    "Fraxinus angustifolia": (3, 8, _WP + "Fraxinus_angustifolia"),  # leaflet
    "Melaleuca ericifolia": (0.5, 1.8, _WP + "Melaleuca_ericifolia"),
    "Cinnamomum camphora": (3 * _IN, 6 * _IN, _NC + "cinnamomum-camphora/"),
    "Syzygium australe": (4, 8, _WP + "Syzygium_australe"),
    "Lagerstroemia indica": (1 * _IN, 3 * _IN, _NC + "lagerstroemia-indica/"),
    "Eucalyptus nicholii": (6, 14, _WP + "Eucalyptus_nicholii"),  # adult leaf
    "Cercis occidentalis": (5, 9, _WP + "Cercis_occidentalis"),  # across, a round blade
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_of(path):
    return list(csv.reader(io.StringIO(path.read_bytes().decode("latin1"))))


def equation(form, a, b, c, d, e, low, high, x):
    """TS4_Growth_eqn_forms.csv; clamped to the equation's range."""
    if form.startswith(("loglogw", "expow")):
        w = {"1": 1.0, "2": math.sqrt(x), "3": x, "4": x * x}[form[-1]]
        inner = math.log(math.log(x + 1)) if form.startswith("loglogw") else x
        y = math.exp(a + b * inner + w * c / 2)
    else:
        y = a + b * x
        if form != "lin":
            y += c * x * x
        if form in ("cub", "quart"):
            y += d * x ** 3
        if form == "quart":
            y += e * x ** 4
    return min(max(y, low), high)


def of_record(q, x):
    return equation(q["eq"], q["a"], q.get("b", 0), q.get("c", 0), q.get("d", 0), q.get("e", 0), q["min"], q["max"], x)


class Sources:
    def __init__(self, utd=None):
        """Without `utd` only `size` works (measure-shade-factor.py)."""
        for name, want in UTD.items() if utd else ():
            # the archive's files end their lines CR LF; a copy saved with LF is the same data
            got = hashlib.sha256((utd / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
            if got != want:
                sys.exit(f"{name}: sha256 {got}, expected {want}")
        self.species = json.loads(INPUTS["species"].read_text())["rows"]
        self.models = json.loads(INPUTS["models"].read_text())["rows"]
        self.allometry = json.loads(INPUTS["allometry"].read_text())
        sizes = json.loads(gzip.decompress(INPUTS["sizes"].read_bytes()))
        self.region_order = self.allometry["meta"]["regionOrder"]
        # TS6: the leaf area equations by trunk diameter, a (region, species) each
        self.curves = {}
        for r in rows_of(utd / "TS6_Growth_coefficients.csv")[1:] if utd else ():
            if r[4].strip() == "leaf area" and r[3].strip() == "dbh":
                num = [float(v or 0) for v in r[8:15]]
                self.curves[r[0], r[1].strip()] = (
                    (r[7], num[0], num[1], num[2], num[3], num[4], num[5], num[6]), int(float(r[16] or 0)))
        # TS3: measured trees, (diameter cm, leaf area index, region)
        raw = rows_of(utd / "TS3_Raw_tree_data.csv") if utd else [[]]
        col = {k: i for i, k in enumerate(raw[0])}
        self.trees = collections.defaultdict(list)
        for r in raw[1:]:
            try:
                dbh, leaf, crown = (float(r[col[k]]) for k in ("DBH (cm)", "Leaf (m2)", "AvgCdia (m)"))
            except ValueError:
                continue
            if dbh > 0 and leaf > 0 and crown > 0:
                self.trees[r[col["ScientificName"]].strip()].append(
                    (dbh, leaf / (math.pi * crown * crown / 4), r[col["Region"]].strip()))
        # the DataSF list's trees of each row: (diameter, tenths of an inch; record)
        row_of = {n: i for i, r in enumerate(self.species) for n in r["names"]}
        self.street = collections.defaultdict(list)
        for listed, dbh in zip(sizes["sp"], sizes["dbh"]):
            row = row_of.get(sizes["species"][listed])
            if row is not None and dbh > 0:
                self.street[row].append((dbh, sizes["speciesAllometry"][listed]))
        every = [d * 0.254 for v in self.street.values() for d, _ in v if d != 30]
        self.any_dbh = st.median(sorted(every))

    def curve(self, name):
        """(how found, region, species, the equations)."""
        genus = name.split()[0]
        for how, match in (("species", lambda s: s == name), ("genus", lambda s: s.split()[0] == genus)):
            regions = sorted({r for r, s in self.curves if match(s)},
                             key=lambda r: (self.region_order.index(r) if r in self.region_order else 99, r))
            if regions:
                found = [(s, self.curves[r, s]) for r, s in self.curves if r == regions[0] and match(s)]
                species, (eq, _) = max(found, key=lambda v: v[1][1])
                return how, regions[0], species, [eq]
        broad = [eq for (r, s), (eq, _) in self.curves.items()
                 if r == "NoCalC" and s.split()[0] not in ("Pinus", "Sequoia", "Washingtonia", "Phoenix")]
        return "broadleaf median", "NoCalC", None, broad

    def size(self, row):
        """Median trunk diameter (cm), crown diameter and height (m), and the model's scale."""
        key = self.species[row]["key"]
        listed = self.street.get(row, [])
        dbh = st.median([d * 0.254 for d, _ in listed if d != 30] or [d * 0.254 for d, _ in listed] or [self.any_dbh])
        equations = self.allometry["equations"]
        override = next((o["record"] for o in self.allometry["overrides"] if o["species"] == key), None)
        common = collections.Counter(a for _, a in listed if a >= 0).most_common(1)
        if override:
            records = [override]
        elif common:
            records = [equations[common[0][0]]]
        else:
            records = [equations[k] for k in self.allometry["broadleaf"]]
        d, h = (st.median([of_record(x[part], min(max(dbh, x["dbhCm"][0]), x["dbhCm"][1])) for x in records])
                for part in ("crown", "height"))
        return dbh, d, h, (2 * d / 6 + h / 10) / 3

    def row(self, row):
        r = self.species[row]
        key = r["key"]
        dbh, crown, height, scale = self.size(row)
        name = SAME.get(key) or STAND_IN.get(key) or key
        how, region, found, equations = self.curve(name)
        if found is None and name.split()[0] in CONIFERS:
            how, region, found, equations = self.curve("Pinus radiata")
            how = "conifer"
        if key in STAND_IN:
            how = "stand-in"
        leaf = st.median([equation(*eq, dbh) for eq in equations])
        curve = leaf / (math.pi * crown * crown / 4)
        own = self.trees.get(SAME.get(key, key), [])
        near = [t for t in own if (1 - NEAR) * dbh <= t[0] <= (1 + NEAR) * dbh]
        curve_name = f"{how} {region} {found}" if found else f"{how} {region}"
        if len(near) >= MIN_TREES:
            lai = st.median([t[1] for t in near])
            used = (f"{len(near)} measured trees of {SAME.get(key, key)} "
                    f"({', '.join(sorted({t[2] for t in near}))}); curve {curve_name} gave {curve:.2f}")
        else:
            lai = curve
            used = f"curve {curve_name}; {len(near)} measured trees near that trunk"
        length = r["leaf"]["lengthCm"]
        if length and None not in length and r["leaf"]["type"] != "compound":
            mm, blade = round((length[0] + length[1]) * 5), "species file"
        elif key in LEAF_CM:
            low, high, source = LEAF_CM[key]
            mm, blade = round((low + high) * 5), source
        else:
            mm, blade = 0, "unknown"
        return {
            "row": row, "key": key, "trees": r["trees"], "dbhCm": round(dbh, 1), "crownM": crown, "heightM": height,
            "scale": scale, "lai": lai, "curveLai": curve, "laiFrom": used, "measured": len(near) >= MIN_TREES,
            "bladeMm": mm, "bladeFrom": blade,
            "table": [row, mm, round(scale * 1000), round(lai * 100)],
        }


def table_rs(sources):
    rows = [sources.row(i) for i in sources.models]
    digests = [(p.relative_to(ROOT).as_posix(), sha(p)) for p in INPUTS.values()] + sorted(UTD.items())
    sourced = [r for r in rows if r["bladeMm"]]
    total = sum(r["trees"] for r in rows)
    out = [
        "// Written by scripts/vegetation/build-measured-leaves.py; do not edit.",
        "// Source of the leaf area: USDA Urban Tree Database, RDS-2016-0005 (McPherson, van",
        "// Doorn, Peper 2016). Blade lengths: sf-tree-species-v1.json and the script's LEAF_CM.",
        "// Inputs (sha256):",
    ]
    out += [f"//   {digest}  {name}" for name, digest in digests]
    out += [
        f"// Blade length sourced for {len(sourced)} of {len(rows)} rows, "
        f"{100 * sum(r['trees'] for r in sourced) / total:.1f} % of their trees; the rest use the kind's guess.",
        f"// Leaf area index from measured trees for {sum(r['measured'] for r in rows)} rows, else from curves.",
        "// [species row, blade length mm (0: unknown), scale x1000, leaf area index x100]",
        "#[rustfmt::skip]",
        f"pub(super) const TABLE: [[u16; 4]; {len(rows)}] = [",
    ]
    for r in rows:
        out.append(f"    [{', '.join(map(str, r['table']))}], // {r['key']}. LAI: {r['laiFrom']}. Blade: {r['bladeFrom']}")
    out.append("];")
    return "\n".join(out) + "\n", rows


# ---- the leaf canvases: a CPU port of props_leaf_shapes.wgsl `pr_lsh_draw` ----

def shapes():
    base = dict(aspect=.3, count=4, length=.33, slender=2.4, angle=52, widest=.95, taper=.75, teeth=0, tooth=0,
                petiole=.1, opposite=False, lobes=[0] * 4)
    kinds = []
    for line in SHAPES_RS.read_text().split("pub const SHAPES")[1].split("\n];")[0].split("\n"):
        line = line.strip()
        if line.startswith("shoot("):
            kinds.append(dict(base, name=line.split('"')[1]))
        elif line.startswith("LeafShape {"):
            d = dict(base, name=re.search(r'shoot\("(\w+)"\)', line).group(1))
            for k, v in re.findall(r"(\w+): (\[[^\]]*\]|true|false|-?[\d.]+)", line):
                if v in ("true", "false"):
                    d[k] = v == "true"
                elif v.startswith("["):
                    d[k] = [float(n) for n in v.strip("[]").split(",")]
                else:
                    d[k] = float(v)
            kinds.append(d)
    assert len(kinds) == 15, "leaf_shapes.rs SHAPES"
    return kinds


def fract(x):
    return x - math.floor(x)


def noise(i, j):
    return fract(math.sin(i * 127.1 + j * 311.7) * 43758.5453)


def clamp(x, a, b):
    return min(max(x, a), b)


def reach(x, u, asp):
    """How far from (x, 0) along u a leaf may run inside the polygon."""
    e = asp / .375
    best = min(asp / max(u[1], 1e-3), e * (1 - x) / max(u[1] + e * u[0], 1e-3))
    w = u[1] - 4 * asp * u[0]
    return min(best, 4 * asp * x / w) if w > 0 else best


def leaves(k, seed):
    palm = k["count"] < .5
    n = max(k["count"], 1)
    length, asp, angle = k["length"], k["aspect"], math.radians(k["angle"])
    lobes = [math.radians(k["lobes"][0]), k["lobes"][1], math.radians(k["lobes"][2]), k["lobes"][3]]
    x0 = .05
    xe = k["petiole"] if palm else clamp(1 - .85 * length, .5, .92)
    gap = (xe - x0) / n
    sway = min(.14, .5 * gap * max(math.sin(angle), .05) / length)
    out = []
    for side in ([1] if palm else [1, -1]):
        items = []
        if palm:
            h = noise(seed, 7)
            for j in range(3):
                a = [0, lobes[0], lobes[2]][j]
                run = [length, lobes[1], lobes[3]][j] * (.86 + .14 * fract(h * (3.7 + 5.1 * j)))
                items.append((xe, 0, a, run, 0.0, j))
        else:
            off = .5 if k["opposite"] else (.25 if side < 0 else .75)
            for i in range(int(n)):
                h = noise(i, seed + (91 if side > 0 else 57))
                node = noise(i, seed + 40) if k["opposite"] else h
                ox = x0 + (i + off + (node - .5) * .3) * gap
                a = angle + (fract(h * 23.71) - .5) * 2 * sway
                t = clamp(((i + .5) / n - .55) / .45, 0, 1)
                run = length * (.78 + .27 * fract(h * 71.13)) * (1 - .3 * t * t * (3 - 2 * t))
                items.append((ox, 0, a, run, k["petiole"], i))
            if side > 0:
                h = noise(n + 3, seed + 11)
                items.append((xe, 0, 0, min(length * (.72 + .2 * h), .97 - xe), .5 * k["petiole"], "t"))
        for ox, oy, a, run, stalk, j in items:
            d = (math.cos(a), math.sin(a))
            if not palm:
                wide = stalk + (1 - stalk) * .5 ** (1 / k["widest"])
                v = (wide * d[0] + .5 / k["slender"] * -d[1], wide * d[1] + .5 / k["slender"] * d[0])
                run = min(run, .93 * min(reach(ox, d, asp), reach(ox, v, asp)))
            out.append((ox, oy, d, run, stalk, side if j != "t" else 1, palm, j))
    return out


def inside(k, leaf, x, y):
    ox, oy, d, length, stalk, side, palm, j = leaf
    if palm:
        ys = abs(y)
    elif j == "t":
        ys = y
    else:
        if y * side < 0:
            return False
        ys = abs(y)
    fx, fy = x - ox, ys - oy
    qx = fx * d[0] + fy * d[1]
    qy = d[0] * fy - d[1] * fx
    t = (qx - length * stalk) / max(length * (1 - stalk), 1e-4)
    if t <= 0 or t >= 1:
        return False
    s = t ** k["widest"]
    profile = max(4 * s * (1 - s), 0) ** k["taper"]
    if k["teeth"] > .5:
        profile *= 1 - k["tooth"] * (1 - fract(t * k["teeth"]))
    return abs(qy) <= length * .5 / k["slender"] * profile


def half_width(x):
    """The polygon over its length, as a share of its half-width."""
    return max(min(4 * x, 1, (1 - x) / .375), 0)


def canvas_stats(k, seeds=6, nx=160, ny=96):
    """(a drawn blade over the polygon's length, the share of the polygon drawn)."""
    asp = k["aspect"]
    hit = total = 0
    lengths = []
    for seed in range(seeds):
        drawn = leaves(k, seed)
        lengths += [leaf[3] * (1 - leaf[4]) for leaf in drawn if not (k["count"] < .5 and leaf[7] != 0)]
        for ix in range(nx):
            x = (ix + .5) / nx
            hw = asp * half_width(x)
            for iy in range(ny):
                y = ((iy + .5) / ny * 2 - 1) * asp
                if abs(y) <= hw:
                    total += 1
                    hit += any(inside(k, leaf, x, y) for leaf in drawn)
    return st.mean(lengths), hit / total


def canvas_drift():
    """The constants of measured.rs that differ from a resample of leaf_shapes.rs."""
    text = (CANOPY / "measured.rs").read_text()
    wrong = []
    stats = [canvas_stats(k) for k in shapes()]
    for name, at in (("CANVAS_BLADE", 0), ("CANVAS_COVER", 1)):
        have = [float(v) for v in re.search(name + r": \[f32; 15\] = \[([^\]]*)\]", text).group(1).split(",")]
        want = [s[at] for s in stats]
        if any(abs(a - b) > .001 for a, b in zip(have, want)):
            wrong.append(f"{name}: measured.rs {have}, sampled {[round(v, 3) for v in want]}")
    return wrong


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--utd", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    text, rows = table_rs(Sources(a.utd))
    if a.report:
        a.report.write_text(json.dumps(rows, indent=1) + "\n")
    wrong = canvas_drift()
    if a.check:
        if not TABLE_RS.exists() or TABLE_RS.read_text() != text:
            wrong.append(f"{TABLE_RS.relative_to(ROOT)} differs from its inputs")
    else:
        TABLE_RS.write_text(text)
    for w in wrong:
        print(w, file=sys.stderr)
    print(f"{len(rows)} rows; blade sourced {sum(bool(r['bladeMm']) for r in rows)}; "
          f"measured leaf area {sum(r['measured'] for r in rows)}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()

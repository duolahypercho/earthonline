#!/usr/bin/env python3
"""Leaf colours for the street-tree species, from measured leaf spectra.

Writes native/eo-props/data/leaf-colours-v1.json: for every species key of
survey-models-v1.json.gz, the diffuse reflectance of the leaf's upper face as
linear sRGB (Rec.709 primaries, D65, reflectance 1 = [1,1,1]), and the
transmittance where a source measured it. CIE 1931 2-degree observer, D65,
spectra read over 400-700 nm (end values held out to 380 and 780 nm).

Run (offline once the sources are in SOURCES):

    python build-leaf-colours.py SOURCES [--out FILE]

SOURCES holds one folder per data set. Licences and citations are in
native/eo-props/data/leaf-colours-v1.NOTICE.txt.

  angers/export.csv     https://www.ecosis.org/api/package/<name>/export?metadata=true
  lopex/export.csv      with <name> = the ecosis_id of the source (see SOURCE_INFO)
  uwbnl/export.csv      (the same public export)
  ngee_pr/export.csv
  fft_r/export.csv
  fft_t/export.csv
  cabo/ref_spec.csv     files of the CABO 2018-2019 v2 package on data.ecosis.org
  cabo/trans_spec.csv
  sb_drydown/all_data.csv                  the Santa Barbara drydown package file
  talladega/tall_2018_ecosis_spectra.csv   the Talladega package files
  talladega/tall_2018_ecosis_spectra_metadata_v2.csv
  shanghang/Shanghang_{reflectance,transmittance,traits}.xlsx   zenodo.org/records/24183783
  cmf/colour_science-0.4.7-py3-none-any.whl   PyPI, for the CIE tables

Needs numpy only.

Gloss. An integrating sphere also collects the light mirrored off the leaf's
surface. Sphere spectra have the Fresnel reflectance of that surface taken
off (flat over the visible), for a refractive index of 1.425 (Gausman, Allen
& Escobar 1974, Applied Optics 13:109, mean for plant cell walls) at the 8
degrees such spheres light at: 0.0307. Leaf-clip readings carry nearly as
much surface light: for woody species measured both ways they sit only
slightly under the sphere's. So a clip reading has 0.0307 less that median
gap taken off, the gap being worked out from the sources on every run.
Transmittance is not changed.

Levels, first that has data: exact species; mean of the genus; of the family;
of the leaf habit. Above species level every species counts once, however
many of its leaves were measured, and only woody plants count. Purple-leaved
trees are left out: no source measured a purple leaf of those kinds.
"""
import argparse
import ast
import collections
import csv
import gzip
import json
import pathlib
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

csv.field_size_limit(10**9)
ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "native/eo-props/data"
NM = np.arange(400, 701)
REFRACTIVE_INDEX = 1.425
INCIDENCE_DEG = 8.0

SOURCE_INFO = {
    "angers": ("ANGERS Leaf Optical Properties Database (2003)", "Other (Open), as stated on EcoSIS",
               "angers-leaf-optical-properties-database--2003-", "integrating sphere, single fresh leaves"),
    "lopex": ("LOPEX93 Leaf Optical Properties Experiment", "Other (Open), as stated on EcoSIS",
              "leaf-optical-properties-experiment-database--lopex93-", "integrating sphere, single fresh leaves"),
    "cabo": ("CABO 2018-2019 Leaf-Level Spectra v2", "CC BY",
             "cabo-2018-2019-leaf-level-spectra-v2", "integrating sphere, fresh leaf samples"),
    "uwbnl": ("UW-BNL NASA HyspIRI Airborne Campaign leaf spectra", "CC BY",
              "uw-bnl-nasa-hyspiri-airborne-campaign-leaf-and-canopy-spectra-and-trait-data",
              "leaf clip (reflectance), integrating sphere (transmittance)"),
    "ngee_pr": ("NGEE Tropics G-LiHT Puerto Rico 2017 leaf spectra", "ODC-BY",
                "ngee-tropics-gliht-puerto-rico-campaign-leaf-spectral-reflectance-and-transmittance-march-2017",
                "leaf clip or integrating sphere, single fresh leaves"),
    "fft_r": ("NASA FFT leaf reflectance, northern temperate forests", "CC BY",
              "nasa-fft-project-leaf-reflectance-morphology-and-biochemistry-for-northern-temperate-forests",
              "leaf clip, fresh leaves and needles"),
    "fft_t": ("NASA FFT leaf transmittance, northern temperate forests", "ODC-BY",
              "nasa-fft-project-leaf-transmittance-morphology-and-biochemistry-for-northern-temperate-forests",
              "integrating sphere, fresh leaves and needles"),
    "sb_drydown": ("Tabletop leaf drydowns, Santa Barbara (2025)", "ODC-PDDL",
                   "tabletop-leaf-drydowns-to-relate-leaf-spectra-and-leaf-water--santa-barbara--ca-",
                   "leaf clip, single leaves; only each leaf's first (wettest) reading"),
    "talladega": ("2018 Talladega National Forest leaf spectra", "Other (Public Domain)",
                  "2018-talladega-national-forest--leaf-level-reflectance-spectra-and-foliar-traits",
                  "leaf clip, fresh leaves"),
    "shanghang": ("Shanghang leaf optical properties database", "CC BY 4.0",
                  "https://zenodo.org/records/24183783", "integrating sphere, single fresh leaves"),
}

# genus: (family, habit) of the woody plants in the sources. E evergreen broadleaf,
# D deciduous broadleaf, C conifer, P palm.
WOODY = {}
for habit, family, genera in (
    ("D", "Sapindaceae", "Acer Aesculus Sapindus"),
    ("D", "Platanaceae", "Platanus"),
    ("D", "Betulaceae", "Alnus Betula Carpinus Corylus Ostrya"),
    ("D", "Fagaceae", "Fagus Castanea Quercus"),
    ("E", "Fagaceae", "Castanopsis Lithocarpus"),
    ("D", "Oleaceae", "Fraxinus Syringa"),
    ("E", "Oleaceae", "Ligustrum Osmanthus"),
    ("D", "Salicaceae", "Populus Salix"),
    ("D", "Juglandaceae", "Juglans Carya Cyclocarya"),
    ("D", "Fabaceae", "Robinia Cercis Cytisus"),
    ("E", "Fabaceae", "Andira Albizia Hymenaea Inga Lysiloma Ormosia Pterocarpus Delonix"),
    ("D", "Rosaceae", "Prunus Crataegus Sorbus Malus Oemleria Holodiscus Spiraea Rosa"),
    ("E", "Rosaceae", "Heteromeles"),
    ("D", "Magnoliaceae", "Liriodendron"),
    ("E", "Magnoliaceae", "Magnolia Manglietia"),
    ("D", "Altingiaceae", "Liquidambar"),
    ("D", "Malvaceae", "Tilia Guazuma"),
    ("E", "Malvaceae", "Ceiba Thespesia"),
    ("D", "Ulmaceae", "Ulmus"),
    ("D", "Cannabaceae", "Celtis Trema"),
    ("D", "Moraceae", "Morus"),
    ("E", "Moraceae", "Ficus"),
    ("E", "Myrtaceae", "Eucalyptus Agonis Syzygium Pimenta"),
    ("E", "Lauraceae", "Laurus Persea Cinnamomum Phoebe Machilus Ocotea Licaria"),
    ("E", "Ericaceae", "Arctostaphylos Rhododendron Kalmia Chamaedaphne Ledum"),
    ("D", "Anacardiaceae", "Rhus Choerospondias Cotinus"),
    ("E", "Anacardiaceae", "Pistacia Anacardium Malosma"),
    ("E", "Aquifoliaceae", "Ilex"),
    ("E", "Elaeocarpaceae", "Elaeocarpus"),
    ("E", "Rutaceae", "Citrus Zanthoxylum"),
    ("E", "Lythraceae", "Bucida"),
    ("D", "Lythraceae", "Punica"),
    ("E", "Rhamnaceae", "Ceanothus Krugiodendron"),
    ("D", "Rhamnaceae", "Rhamnus Frangula"),
    ("D", "Cornaceae", "Cornus"),
    ("D", "Nyssaceae", "Nyssa"),
    ("E", "Viburnaceae", "Viburnum"),
    ("E", "Proteaceae", "Hakea"),
    ("D", "Bignoniaceae", "Spathodea"),
    ("E", "Bignoniaceae", "Tabebuia"),
    ("E", "Meliaceae", "Guarea Swietenia Trichilia"),
    ("E", "Theaceae", "Schima"),
    ("C", "Pinaceae", "Abies Larix Picea Pinus Tsuga"),
    ("C", "Cupressaceae", "Calocedrus Juniperus Thuja"),
    ("P", "Arecaceae", "Chamaerops Phoenix Roystonea Acrocomia"),
    # woody, evergreen, seen only in the tropical set
    ("E", "Burseraceae", "Bursera Tetragastris"),
    ("E", "Calophyllaceae", "Calophyllum Mammea"),
    ("E", "Clusiaceae", "Clusia"),
    ("E", "Polygonaceae", "Coccoloba"),
    ("E", "Sapotaceae", "Chrysophyllum Manilkara Sideroxylon"),
    ("E", "Boraginaceae", "Cordia Bourreria"),
    ("E", "Phyllanthaceae", "Hieronyma"),
    ("E", "Euphorbiaceae", "Alchornea Gymnanthes"),
    ("E", "Malpighiaceae", "Byrsonima"),
    ("E", "Combretaceae", "Terminalia Buchenavia"),
):
    for g in genera.split():
        WOODY[g] = (family, habit)
# Species whose habit is not their genus's.
HABIT_OF = {
    "quercus ilex": "E", "quercus agrifolia": "E", "quercus glauca": "E", "quercus chrysolepis": "E",
    "quercus wislizeni": "E", "quercus wislizenii": "E", "prunus laurocerasus": "E",
    "prunus lusitanica": "E", "viburnum plicatum": "D", "rhododendron calophytum": "E",
    "magnolia acuminata": "D", "rhus lancea": "E", "larix laricina": "C",
}
# Spellings and authorities' synonyms.
SYNONYM = {
    "quercus falcate": "quercus falcata", "quercus wislizeni": "quercus wislizenii",
    "citrus ×limon": "citrus x limon", "populus ×canadensis": "populus x canadensis",
}
FFT_CODES = {"ACSM": "Acer saccharum", "CAOV": "Carya ovata", "FRAM": "Fraxinus americana",
             "POGR": "Populus grandidentata"}


def binomial(name):
    """'Acer negundo L. 'Variegatum'' -> 'acer negundo'; a bare genus stays one word."""
    name = re.sub(r"'[^']*'", " ", name.replace("×", "x ")).strip()
    w = name.split()
    if not w:
        return ""
    if w[0].lower() == "x":
        w = w[1:]
    if len(w) > 2 and w[1].lower() == "x":
        s = f"{w[0]} x {w[2]}".lower()
    elif len(w) > 1 and re.fullmatch(r"[a-z-]{3,}", w[1]) and w[1] != "linnaeus":
        s = f"{w[0]} {w[1]}".lower()
    else:
        s = w[0].lower()
    return SYNONYM.get(s, s)


def ornamental_colour(name):
    """A variegated, yellow or purple cultivar: not the species' own green."""
    return bool(re.search(r"Variegat|Gold|Aureus|Silver|Frisia|Purpur", name))


# ---------------------------------------------------------------- colour
def cie_tables(wheel, illuminant="D65"):
    z = zipfile.ZipFile(wheel)

    def entry(path, table, key):
        tree = ast.parse(z.read(path).decode())
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                if getattr(target, "id", None) == table:
                    for k, v in zip(node.value.keys, node.value.values):
                        if ast.literal_eval(k) == key:
                            return ast.literal_eval(v)
        raise KeyError(key)

    cmf = entry("colour/colorimetry/datasets/cmfs.py", "DATA_CMFS_STANDARD_OBSERVER",
                "CIE 1931 2 Degree Standard Observer")
    d65 = entry("colour/colorimetry/datasets/illuminants/sds.py", "DATA_ILLUMINANTS_CIE", illuminant)
    wl = np.arange(380, 781)
    at = lambda d: np.array([d[k] for k in sorted(d)], float)
    xyz = np.stack([np.interp(wl, sorted(cmf), at(cmf)[:, i]) for i in range(3)])
    ill = np.interp(wl, sorted(d65), at(d65))
    return wl, xyz * ill / np.sum(xyz[1] * ill)


XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [0.0556434, -0.2040259, 1.0572252]])


class Colour:
    def __init__(self, wheel):
        self.wl, weights = cie_tables(wheel)
        self.wheel = wheel
        self.weights = np.einsum("ij,jk->ik", XYZ_TO_RGB, weights)

    def rgb(self, spectrum, nm=NM):
        return np.einsum("ij,j->i", self.weights, np.interp(self.wl, nm, spectrum))


def surface_reflectance(n=REFRACTIVE_INDEX, deg=INCIDENCE_DEG):
    i = np.radians(deg)
    t = np.arcsin(np.sin(i) / n)
    rs = (np.cos(i) - n * np.cos(t)) / (np.cos(i) + n * np.cos(t))
    rp = (n * np.cos(i) - np.cos(t)) / (n * np.cos(i) + np.cos(t))
    return float((rs * rs + rp * rp) / 2)


# ---------------------------------------------------------------- sources
# A leaf is (source, name, "R" or "T", sphere?, spectrum over NM as a ratio).
def spectrum(row, scale):
    try:
        v = np.array([float(row[str(w)]) for w in NM])
    except (ValueError, KeyError):
        return None
    return v * scale if np.isfinite(v).all() else None


def table(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        yield from csv.DictReader(f)


def xlsx(path):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in s.iter(ns + "t")) for s in root.findall(ns + "si")]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(ns + "row"):
        cells = {}
        for c in row.findall(ns + "c"):
            col = 0
            for ch in re.match("[A-Z]+", c.get("r")).group():
                col = col * 26 + ord(ch) - 64
            v = c.find(ns + "v")
            if v is None:
                cells[col] = "".join(t.text or "" for t in c.iter(ns + "t"))
            else:
                cells[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(cells)
    head = rows[0]
    return [{head[k]: r.get(k, "") for k in head} for r in rows[1:]]


def leaves(src):
    for s in ("angers", "lopex"):
        for r in table(src / s / "export.csv"):
            kind = r["Measurement_type"][:1].upper()
            if kind and r["Latin Name"].strip():
                yield s, r["Latin Name"], kind, True, spectrum(r, 1.0)

    for kind, f in (("R", "ref_spec.csv"), ("T", "trans_spec.csv")):
        for r in table(src / "cabo" / f):
            yield "cabo", r["species"], kind, True, spectrum(r, 1.0)

    for r in table(src / "uwbnl/export.csv"):
        kind = r["Measurement Quantity"][:1]
        sphere = r["Acquisition Method"] == "IS"
        wanted = sphere if kind == "T" else r["Acquisition Method"] == "LC"
        if r["Leaf_or_Canopy"] == "leaf" and wanted and r["Latin Genus"]:
            yield "uwbnl", f'{r["Latin Genus"]} {r["Latin Species"]}', kind, sphere, spectrum(r, 1.0)

    for r in table(src / "ngee_pr/export.csv"):
        if r["Leaf_Age"].strip() in ("Mature", "Mature-Old") and r["QA_QC_Flag"] != "1":
            name = f'{r["Latin Genus"]} {r["Latin Species"]}'
            yield ("ngee_pr", name, r["Measurement"][:1], "Sphere" in r["Foreoptic Type"],
                   spectrum(r, 0.01))

    for s, kind, sphere, scale in (("fft_r", "R", False, 1.0), ("fft_t", "T", True, 0.01)):
        for r in table(src / s / "export.csv"):
            name = f'{r["Latin Genus"]} {r["Latin Species"]}'.strip()
            name = name or FFT_CODES.get(r["USDA Symbol"], "")
            bad = "BAD" in r.get("COMMENTS", "").upper()
            if name and not bad:
                yield s, name, kind, sphere, spectrum(r, scale)

    wettest = {}
    for r in table(src / "sb_drydown/all_data.csv"):
        water = float(r["lwa(g/cm2)"] or 0)
        if water >= wettest.get(r["sample_id"], (-1, None))[0]:
            wettest[r["sample_id"]] = (water, r)
    for _, r in wettest.values():
        yield "sb_drydown", r["species_binom"].capitalize(), "R", False, spectrum(r, 1.0)

    names = {r["Sample_ID"]: f'{r["Genus"].strip()} {r["Species"].strip()}'
             for r in table(src / "talladega/tall_2018_ecosis_spectra_metadata_v2.csv")}
    with open(src / "talladega/tall_2018_ecosis_spectra.csv", newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        head = next(rows)
        wl = np.array([float(h) for h in head[1:]])
        order = np.argsort(wl, kind="stable")
        for row in rows:
            v = np.array([float(x) for x in row[1:]])
            yield ("talladega", names[row[0]], "R", False,
                   np.interp(NM, wl[order], v[order]) * 0.01)

    latin = {r["Sample_#"]: r["Latin Name"] for r in xlsx(src / "shanghang/Shanghang_traits.xlsx")}
    for kind, f in (("R", "reflectance"), ("T", "transmittance")):
        for r in xlsx(src / f"shanghang/Shanghang_{f}.xlsx"):
            yield "shanghang", latin[r["Sample_#"]], kind, True, spectrum(r, 1.0)


def usable(name, kind, v):
    """Why a reading is not used, or None."""
    if ornamental_colour(name):
        return "ornamental cultivar"
    if v is None or v.max() > 1.5 or v.min() < -0.02:
        return "not a ratio spectrum"
    # A green leaf reflects more green (550) than red (670), and is not near white.
    if not binomial(name) or (kind == "R" and not (v[150] > v[270] and 0.02 < v[150] < 0.5)):
        return "not a green leaf"
    return None


def clip_gap(readings):
    """Median, over woody species measured both ways, of sphere less leaf clip."""
    per = collections.defaultdict(lambda: {True: [], False: []})
    for _, name, kind, sphere, v in readings:
        key = binomial(name)
        if kind == "R" and " " in key and key.split()[0].capitalize() in WOODY:
            per[key][sphere].append(v)
    gaps = [np.mean(d[True]) - np.mean(d[False]) for d in per.values()
            if len(d[True]) >= 5 and len(d[False]) >= 5]
    return float(np.median(gaps)), len(gaps)


def load(src):
    """Per species: its leaves' spectra, checked and with the surface light taken off."""
    readings = []
    rejected = collections.Counter()
    for source, name, kind, sphere, v in leaves(src):
        why = usable(name, kind, v)
        if why:
            rejected[source, why] += 1
        else:
            readings.append((source, name, kind, sphere, v))
    gap, pairs = clip_gap(readings)
    gloss = surface_reflectance()
    term = {True: gloss, False: gloss - gap}
    species = collections.defaultdict(lambda: {"R": [], "T": [], "raw": [], "src": set()})
    clipped = collections.Counter()
    for source, name, kind, sphere, v in readings:
        d = species[binomial(name)]
        d["src"].add(source)
        if kind == "R":
            if sphere:
                d["raw"].append(v)
            clipped["values"] += v.size
            clipped["below zero"] += int((v < term[sphere]).sum())
            v = v - term[sphere]
        d[kind].append(np.clip(v, 0, 1))
    removed = {"sphere": round(gloss, 4), "leaf_clip": round(gloss - gap, 4),
               "woody_species_compared": pairs}
    return species, rejected, clipped, removed


# ---------------------------------------------------------------- species
def pooled(members, species):
    """One value per species, then their mean."""
    out = {"n": 0, "nt": 0, "src": set()}
    for kind in ("R", "T", "raw"):
        means = [np.mean(species[m][kind], axis=0) for m in members if species[m][kind]]
        out[kind] = np.mean(means, axis=0) if means else None
    for m in members:
        out["n"] += len(species[m]["R"])
        out["nt"] += len(species[m]["T"])
        out["src"] |= species[m]["src"]
    return out


def target_habit(row):
    family, leaf = row["family"], row["leaf"]
    if family == "Arecaceae":
        return "P"
    if leaf["type"] in ("needle", "scale") or family in (
            "Pinaceae", "Cupressaceae", "Araucariaceae", "Podocarpaceae", "Taxaceae"):
        return "C"
    return "D" if leaf["persistence"] == "deciduous" else "E"


def pick(key, row, species):
    name = binomial(key)
    genus = name.split()[0].capitalize()
    if " " in name and species.get(name, {}).get("R"):
        return "species", [name]
    woody = [m for m in species if m.split()[0].capitalize() in WOODY and species[m]["R"]]
    habit = target_habit(row)
    for level, members in (
        ("genus", [m for m in woody if m.split()[0].capitalize() == genus]),
        ("family", [m for m in woody if WOODY[m.split()[0].capitalize()][0] == row["family"]]),
        ("habit", [m for m in woody
                   if HABIT_OF.get(m, WOODY[m.split()[0].capitalize()][1]) == habit]),
    ):
        if members:
            return level, members
    return None, []


def check(colour):
    """A flat spectrum, and the ColorChecker's foliage patch against its published sRGB."""
    flat = colour.rgb(np.full(NM.size, 0.2))
    assert np.abs(flat - 0.2).max() < 0.002, flat
    path = "colour/characterisation/datasets/colour_checkers/sds.py"
    tree = ast.parse(zipfile.ZipFile(colour.wheel).read(path).decode())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and node.target.id == "DATA_BABELCOLOR_AVERAGE":
            patch = next(ast.literal_eval(v) for k, v in zip(node.value.keys, node.value.values)
                         if ast.literal_eval(k) == "foliage")
    nm = np.array(sorted(patch))
    # The published sRGB is the D50 colour of the patch, Bradford-adapted to D65.
    wl, weights = cie_tables(colour.wheel, "D50")
    xyz = np.einsum("ij,j->i", weights, np.interp(wl, nm, [patch[k] for k in nm]))
    d65 = cie_tables(colour.wheel)[1].sum(axis=1)
    bradford = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    gain = np.einsum("ij,j->i", bradford, d65) / np.einsum("ij,j->i", bradford, weights.sum(axis=1))
    xyz = np.linalg.solve(bradford, gain * np.einsum("ij,j->i", bradford, xyz))
    lin = np.einsum("ij,j->i", XYZ_TO_RGB, xyz)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055) * 255
    published = np.array([87, 108, 67])  # BabelColor / X-Rite "foliage", sRGB
    assert np.abs(enc - published).max() < 4, enc
    print("check: flat 0.2 ->", np.round(flat, 5), "; foliage sRGB", np.round(enc, 1),
          "published", published)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, default=DATA / "leaf-colours-v1.json")
    args = ap.parse_args()
    wheel = next((args.sources / "cmf").glob("colour_science-*.whl"))
    colour = Colour(wheel)
    check(colour)

    species, rejected, clipped, removed = load(args.sources)
    with gzip.open(DATA / "survey-models-v1.json.gz") as f:
        keys = [r["key"] for r in json.load(f)]
    rows = {r["key"]: r for r in json.loads((DATA / "sf-tree-species-v1.json").read_text())["rows"]}

    rnd = lambda v: None if v is None else [round(float(max(c, 0.0)), 4) for c in colour.rgb(v)]
    out, left_out, levels = {}, {}, collections.Counter()
    for key in keys:
        row = rows[key]
        if row["leaf"]["colour"] == "purple":
            left_out[key] = "purple-leaved; no purple leaf of its kind was measured"
            continue
        level, members = pick(key, row, species)
        if level is None:
            left_out[key] = "no measured leaf fits"
            continue
        p = pooled(members, species)
        r, g, b = rnd(p["R"])
        out[key] = {"r": r, "g": g, "b": b, "t": rnd(p["T"]), "under": None,
                    "measured": rnd(p["raw"]), "level": level, "n": p["n"], "nt": p["nt"],
                    "src": sorted(p["src"])}
        levels[level] += 1

    used = sorted({s for v in out.values() for s in v["src"]})
    doc = {
        "meta": {
            "version": "leaf-colours-v1",
            "generator": "scripts/vegetation/build-leaf-colours.py",
            "space": "linear sRGB (Rec.709, D65), reflectance 1 = [1,1,1], CIE 1931 2 deg",
            "fields": {
                "r,g,b": "diffuse reflectance of the upper face (surface light taken off)",
                "t": "transmittance, or null",
                "under": "lower face; null: no open source measured it",
                "measured": "reflectance as an integrating sphere measured it, gloss included; "
                            "mean of the sphere-measured leaves only, or null",
                "level": "species, genus, family or habit mean",
                "n": "leaves behind r,g,b", "nt": "leaves behind t",
            },
            "surface_reflectance_removed": removed,
        },
        "sources": {s: {"title": SOURCE_INFO[s][0], "licence": SOURCE_INFO[s][1],
                        "url": SOURCE_INFO[s][2] if SOURCE_INFO[s][2].startswith("http")
                        else "https://ecosis.org/package/" + SOURCE_INFO[s][2],
                        "geometry": SOURCE_INFO[s][3]} for s in used},
        "left_out": left_out,
        "species": out,
    }
    compact = lambda v: json.dumps(v, separators=(",", ":"), ensure_ascii=False)
    body = ",\n".join(f"  {compact(k)}:{compact(v)}" for k, v in out.items())
    head = ",\n".join(f" {compact(k)}: {compact(doc[k])}" for k in ("meta", "sources", "left_out"))
    args.out.write_text("{\n" + head + ',\n "species": {\n' + body + "\n }\n}\n")

    print("species", len(out), dict(levels), "left out", left_out)
    print("source species", len(species), "leaves R",
          sum(len(d["R"]) for d in species.values()), "T", sum(len(d["T"]) for d in species.values()))
    print("rejected", dict(rejected))
    print("surface term removed", removed, "; reflectance values below it, set to 0:", dict(clipped))
    print("bytes", args.out.stat().st_size)


if __name__ == "__main__":
    sys.exit(main())

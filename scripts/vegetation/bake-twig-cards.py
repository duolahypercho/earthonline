"""Bake the arbor street trees' leaf-cluster cards (eo-props `arbor`, eo-app `--arbor`).

Run headless with the pinned Blender (4.5.3 LTS), from the repository root:

    Blender --background --factory-startup --python scripts/vegetation/bake-twig-cards.py -- \
        --out public/assets/vegetation/arbor

Everything on a card is made here, procedurally, from a fixed seed: each species'
leaf blade (outline, fold, arch, venation), its twigs and their phyllotaxis, its
colours and gloss. No image or model comes from outside (no download, no scan).
Each card is a spray of a twig seen from above, its stem at the card's bottom
centre, rendered orthographically with Cycles into four maps per card:

  * albedo  (sRGB): the leaf's diffuse colour as the camera sees it (the upper,
    adaxial face, or the lower where a leaf is turned over), alpha the leaf mask;
  * normal  (linear): the shading normal in the card's frame (x right, y up the
    card, z out of it toward the eye; OpenGL), alpha the leaves' ambient occlusion
    of one another (Cycles AO, 4 cm);
  * orm     (linear): R the share of the lower face (1 where a leaf shows its
    underside), G roughness, B metalness (0), A the leaf's thickness (1 = 0.6 mm;
    the veins thicker), so the regular props shader (glTF G roughness, B metal)
    reads the same file.

Two cards (variants) per species, side by side in its 512 x 512 tile (each
256 x 512; the normal and orm tiles at half resolution). Six tiles in a 3 x 2
atlas per map. The provenance file records every input, each file's SHA-256 and,
per species, the card's size, its opaque fraction (texels at or over the alpha
test), the mean colour of its leaves and the leaf optics the renderer reads
(eo-render props `--leaf-pbr`).

Leaf colours are linear sRGB albedos. The reference for a green leaf is the
X-Rite ColorChecker "foliage" patch (sRGB 87,108,67; linear 0.095, 0.150,
0.056; luminance Y 0.133) and LOPEX93's fresh broadleaf leaves (Hosgood et al.
1995, JRC EUR 16095 EN: visible reflectance of the upper face about 0.07-0.11).
Each species keeps the foliage patch's chromaticity, its luminance set inside
the LOPEX range by its cited description (darker for the glossy, leathery
evergreens, paler for the plane), and its lower face by its description (paler;
white-felted for Metrosideros excelsa, rust-felted for Magnolia grandiflora).
These per-species luminances are modelling values bounded by those
measurements, not measurements of each species.
"""

import hashlib
import json
import math
import os
import random
import struct
import sys
import zlib

import bpy
import numpy as np

SEED = 1729
# `--v2` (eo-app `--arbor2`): the cards v2, beside v1 (which this script still bakes, unchanged,
# without the flag). Each leaf turned on its own in the spray, not pressed into the card's plane
# facing the eye (rolled about its midrib up to 55 degrees, tipped out of the plane, so the normal
# map carries each leaf's own orientation and a crown's leaves catch the light one by one); each
# leaf's tone over +-20 % (v1 +-9 %), one in seven older or sun-yellowed; side shoots at freer
# angles and lengths; one leaf in twelve lost. A crown of v1 sprays read as one pattern stamped
# over a ball (the owner's review of 2026-12-01).
V2 = "--v2" in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
VERSION = "arbor-cards-v2" if V2 else "arbor-cards-v1"
SUFFIX = "v2" if V2 else "v1"
# (v2) a card is a clump, not a spray: 0.7 of v1's size (so a crown draws twice as many,
# flat: eo-props `card_geo`), all of v1's leaves on it (a dense clump), turned every way round their twigs
V2_CARD_SCALE = 0.7
V2_LEAF_SHARE = 1.0
TILE = 512  # albedo tile (two cards, each TILE/2 x TILE)
AUX = 256  # normal / orm tile
COLS, ROWS = 3, 2
SAMPLES = 48
ALPHA_TEST = 0.5  # the props' alpha test (eo-render props_lib.rs `alpha_test`, the JS foliage material's 0.5)
SUPER = 2  # rendered at SUPER x the albedo tile

# ---------------------------------------------------------------------------
# species (order = the atlas's tile order = eo-props arbor::Taxon order)
# ---------------------------------------------------------------------------
# card: width, height (m; width half the height: a card is half its species' 512 px tile); leaf length range (m, from the cited sources' cm);
# shape: blade outline; width: blade half width over its length; tip: >1 acuminate;
# phyllo: 'alternate' (spiral 137.5), 'opposite' (decussate), 'whorl' (pseudo-whorls at the
# branchlet's end); leaves: per card; petiole (m); fold (deg, V across the midrib); arch.
# colours: linear sRGB albedo, upper (adaxial) and lower (abaxial) face; rough: GGX
# roughness of each face; thick_mm: blade thickness; flip: share of leaves turned to show
# the lower face; t_scale: the leaf's light transmission against a thin mesophytic leaf
# (eo-render props_leaf_pbr.wgsl; 1 = LOPEX93's fresh broadleaf T/R).
SPECIES = [
    {
        "key": "london-plane", "latin": "Platanus x hispanica", "genus": "Platanus",
        # NCSU: leaves 15-18 cm, palmately 3-5 lobed, medium to dark green, paler below.
        "sources": ["https://plants.ces.ncsu.edu/plants/platanus-x-acerifolia/"],
        "card": (0.50, 1.0), "leaf_m": (0.15, 0.18), "shape": "palmate", "width": 0.5, "tip": 1.0,
        "phyllo": "alternate", "leaves": 18, "twigs": 3, "petiole": 0.06, "fold": 10.0, "arch": 0.06,
        "upper": (0.078, 0.114, 0.040), "lower": (0.112, 0.152, 0.074), "rough": (0.62, 0.78),
        "thick_mm": 0.20, "flip": 0.06, "t_scale": 1.0, "twig_col": (0.10, 0.085, 0.06),
    },
    {
        "key": "water-gum", "latin": "Tristaniopsis laurina", "genus": "Tristaniopsis",
        # SelecTree / Landcare: leaves 7-12 cm, narrow-elliptic to lanceolate, glossy dark green above, paler below.
        "sources": ["https://selectree.calpoly.edu/tree-detail/tristaniopsis-laurina",
                    "https://keys.landcareresearch.co.nz/nzmyrtaceae/key/nzmyrtaceae/Media/Html/entities/Tristaniopsis_laurina.htm"],
        "card": (0.40, 0.80), "leaf_m": (0.07, 0.12), "shape": "lanceolate", "width": 0.16, "tip": 1.6,
        "phyllo": "alternate", "leaves": 56, "twigs": 5, "petiole": 0.008, "fold": 14.0, "arch": 0.05,
        "upper": (0.052, 0.085, 0.036), "lower": (0.085, 0.122, 0.064), "rough": (0.38, 0.70),
        "thick_mm": 0.30, "flip": 0.08, "t_scale": 0.75, "twig_col": (0.12, 0.08, 0.06),
    },
    {
        "key": "nz-christmas-tree", "latin": "Metrosideros excelsa", "genus": "Metrosideros",
        # Landcare / RHS: leaves 3-12 cm, elliptic to oblong, thick, dark glossy green above,
        # densely white-tomentose below; opposite.
        "sources": ["https://keys.landcareresearch.co.nz/nzmyrtaceae/key/nzmyrtaceae/Media/Html/entities/Metrosideros_excelsa.htm",
                    "https://www.rhs.org.uk/Plants/11097/wd/Details"],
        "card": (0.40, 0.80), "leaf_m": (0.06, 0.10), "shape": "elliptic", "width": 0.27, "tip": 0.9,
        "phyllo": "opposite", "leaves": 60, "twigs": 5, "petiole": 0.008, "fold": 12.0, "arch": 0.08,
        "upper": (0.049, 0.080, 0.036), "lower": (0.300, 0.310, 0.262), "rough": (0.42, 0.88),
        "thick_mm": 0.45, "flip": 0.16, "t_scale": 0.55, "twig_col": (0.16, 0.14, 0.11),
    },
    {
        "key": "indian-laurel-fig", "latin": "Ficus microcarpa", "genus": "Ficus",
        # NCSU: leaves 5-6 cm (to 10 in 'Nitida'), elliptic, green, glossy; alternate.
        "sources": ["https://plants.ces.ncsu.edu/plants/ficus-microcarpa/"],
        "card": (0.40, 0.80), "leaf_m": (0.05, 0.08), "shape": "elliptic", "width": 0.24, "tip": 1.4,
        "phyllo": "alternate", "leaves": 80, "twigs": 6, "petiole": 0.010, "fold": 8.0, "arch": 0.04,
        "upper": (0.044, 0.075, 0.030), "lower": (0.075, 0.115, 0.050), "rough": (0.32, 0.62),
        "thick_mm": 0.35, "flip": 0.06, "t_scale": 0.70, "twig_col": (0.15, 0.13, 0.10),
    },
    {
        "key": "brisbane-box", "latin": "Lophostemon confertus", "genus": "Lophostemon",
        # Landcare / Stanford: leaves 9-18 cm, elliptic, glossy dark green above, paler below,
        # crowded in pseudo-whorls of 4-5 at the ends of the branchlets.
        "sources": ["https://keys.landcareresearch.co.nz/nzmyrtaceae/key/nzmyrtaceae/Media/Html/entities/Lophostemon_confertus.htm",
                    "https://trees.stanford.edu/ENCYC/TRIcon.htm"],
        "card": (0.50, 1.0), "leaf_m": (0.10, 0.15), "shape": "elliptic", "width": 0.22, "tip": 1.5,
        "phyllo": "whorl", "leaves": 60, "twigs": 6, "petiole": 0.015, "fold": 12.0, "arch": 0.07,
        "upper": (0.056, 0.091, 0.037), "lower": (0.090, 0.135, 0.070), "rough": (0.40, 0.72),
        "thick_mm": 0.35, "flip": 0.08, "t_scale": 0.70, "twig_col": (0.20, 0.11, 0.08),
    },
    {
        "key": "southern-magnolia", "latin": "Magnolia grandiflora", "genus": "Magnolia",
        # NCSU: leaves 13-25 cm, elliptic, thick, glossy dark green above, pale with rusty
        # fuzz beneath; alternate, crowded toward the shoot's tip.
        "sources": ["https://plants.ces.ncsu.edu/plants/magnolia-grandiflora/"],
        "card": (0.50, 1.0), "leaf_m": (0.14, 0.20), "shape": "elliptic", "width": 0.26, "tip": 1.2,
        "phyllo": "alternate", "leaves": 22, "twigs": 4, "petiole": 0.022, "fold": 10.0, "arch": 0.09,
        "upper": (0.036, 0.064, 0.027), "lower": (0.120, 0.075, 0.040), "rough": (0.30, 0.90),
        "thick_mm": 0.50, "flip": 0.14, "t_scale": 0.45, "twig_col": (0.13, 0.10, 0.07),
    },
]


def luminance(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def outline(sp, t):
    """Half width (of the leaf's length) at t along the midrib (0 base, 1 tip), pinnate blades."""
    w = sp["width"]
    tip = sp["tip"]
    # widest a little below the middle; acuminate tips narrow faster
    a = math.sin(math.pi * min(max(t, 0.0), 1.0) ** (0.85 if sp["shape"] == "lanceolate" else 0.95))
    return w * max(a, 0.0) ** (0.75 + 0.35 * tip) * (1.0 - 0.15 * t * t * (tip - 1.0))


def plane_radius(phi):
    """The plane leaf's outline (of its length) at angle phi from the midrib: three main and two
    basal palmate lobes, broad, cut a third to a half of the way in, the tips acute."""
    lobes = [(0.0, 1.0, 0.66), (0.9, 0.94, 0.62), (-0.9, 0.94, 0.62), (1.9, 0.55, 0.55), (-1.9, 0.55, 0.55)]
    r = 0.46
    for at, length, half in lobes:
        d = abs(phi - at)
        if d < half:
            # a triangular lobe: convex flanks to an acute tip
            r = max(r, length * (1.0 - (d / half) ** 1.4) ** 0.75)
    if abs(phi) > 2.45:
        r = min(r, 0.3)
    return r


def blade(sp, length, rng):
    """One leaf blade in its own frame: base at the origin, midrib along +y, upper face +z.
    Returns (verts, faces, uvs, vein) with uvs (across -1..1, along 0..1)."""
    verts, faces, uvs = [], [], []
    fold = math.radians(sp["fold"] * (0.7 + 0.6 * rng.random()))
    arch = sp["arch"] * (0.6 + 0.8 * rng.random())
    twist = (rng.random() - 0.5) * 0.25
    if sp["shape"] == "palmate":
        # a fan from the petiole's junction, 64 spokes, 4 rings
        n, rings = 64, 4
        centre = (0.0, 0.3 * length)
        verts.append((centre[0], centre[1], 0.0))
        uvs.append((0.0, 0.3))
        for k in range(n + 1):
            phi = -math.pi + 2.0 * math.pi * k / n
            r = plane_radius(phi) * length * 0.7
            for j in range(1, rings + 1):
                f = j / rings
                x = math.sin(phi) * r * f
                y = centre[1] + math.cos(phi) * r * f
                verts.append((x, y, 0.0))
                uvs.append((x / (0.7 * length), y / length))
        for k in range(n):
            a0 = 1 + k * rings
            b0 = 1 + (k + 1) * rings
            # counter-clockwise seen from +z (the upper face): phi runs clockwise there
            faces.append((0, b0, a0))
            for j in range(rings - 1):
                faces.append((a0 + j, b0 + j, b0 + j + 1, a0 + j + 1))
    else:
        n_len, n_half = 18, 3
        for i in range(n_len + 1):
            t = i / n_len
            hw = outline(sp, t) * length
            for j in range(-n_half, n_half + 1):
                s = j / n_half
                verts.append((s * hw, t * length, 0.0))
                uvs.append((s, t))
        row = 2 * n_half + 1
        for i in range(n_len):
            for j in range(row - 1):
                a = i * row + j
                faces.append((a, a + 1, a + 1 + row, a + row))
    # fold across the midrib, arch along it, a little twist
    out = []
    for (x, y, z), (u, v) in zip(verts, uvs):
        zz = abs(x) * math.tan(fold) - arch * length * (v * v)
        c, s = math.cos(twist * v), math.sin(twist * v)
        out.append((x * c - zz * s * 0.2, y, zz + x * s * 0.2))
    return out, faces, uvs


def rot(axis, angle, v):
    """Rodrigues rotation of v about a unit axis."""
    ax, ay, az = axis
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = v
    d = ax * x + ay * y + az * z
    cx, cy, cz = ay * z - az * y, az * x - ax * z, ax * y - ay * x
    return (x * c + cx * s + ax * d * (1 - c), y * c + cy * s + ay * d * (1 - c), z * c + cz * s + az * d * (1 - c))


def norm(v):
    l = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / l for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def spray(sp, rng):
    """A twig spray in card metres (x across, y up the card from its stem, z toward the eye):
    twig polylines with radii, and leaves (position, frame, length, flipped). The spray fills
    the card: a leading shoot up its middle, side shoots out to its edges (and, for the small-
    leaved species, shoots off those), leaves along all of them at the species' size."""
    w, h = sp["card"]
    lo, hi = sp["leaf_m"]
    reach = sp["petiole"] + 0.95 * hi  # how far a leaf stands out from its shoot
    twigs = []

    def shoot(base, ang, length, steps=10):
        d = (math.sin(ang), math.cos(ang))
        bend = (rng.random() - 0.5) * 0.4
        pts = []
        for i in range(steps + 1):
            t = i / steps
            a = ang + bend * t
            pts.append((base[0] + math.sin(a) * length * t, base[1] + math.cos(a) * length * t, 0.0))
        return pts

    main_len = h - 0.03 * h - reach
    main = shoot((0.0, 0.03 * h), (rng.random() - 0.5) * 0.12, main_len)
    twigs.append((main, 0.006 if hi > 0.13 else 0.0045, 0.08))
    n_side = sp["twigs"]
    for k in range(n_side):
        at = 0.06 + 0.7 * (k + 0.5) / n_side + (rng.random() - 0.5) * 0.05
        base = main[min(int(at * 10), 10)]
        side = 1.0 if k % 2 == 0 else -1.0
        ang = math.radians((28 + 44 * rng.random()) if V2 else (38 + 24 * rng.random())) * side
        # out to the card's edge (less a leaf's reach), and short of its top
        room_x = (w / 2 - reach - abs(base[0])) / max(abs(math.sin(ang)), 0.2)
        room_y = (h - reach - base[1]) / max(math.cos(ang), 0.2)
        length = max(0.05, min(room_x, room_y) * ((0.6 + 0.4 * rng.random()) if V2 else (0.85 + 0.15 * rng.random())))
        pts = shoot(base, ang, length, 8)
        twigs.append((pts, 0.0035, 0.05))
        if hi < 0.11:
            # small leaves: second-order shoots fill the gaps
            for j in range(2):
                at2 = 0.35 + 0.35 * j + (rng.random() - 0.5) * 0.1
                b2 = pts[min(int(at2 * 8), 8)]
                a2 = ang + math.radians(30 + 20 * rng.random()) * (1.0 if j == 0 else -1.0) * side
                rx = (w / 2 - reach - abs(b2[0])) / max(abs(math.sin(a2)), 0.2)
                ry = (h - reach - b2[1]) / max(math.cos(a2), 0.2)
                l2 = min(rx, ry, 0.45 * length) * (0.8 + 0.2 * rng.random())
                if l2 > 0.04:
                    twigs.append((shoot(b2, a2, l2, 6), 0.0025, 0.0))
    total = sum(sum(math.dist(t[i], t[i + 1]) for i in range(len(t) - 1)) for t, _, _ in twigs)
    leaves = []
    for tw, _, start in twigs:
        n = len(tw) - 1
        length = sum(math.dist(tw[i], tw[i + 1]) for i in range(n))
        count = max(2, round(sp["leaves"] * length / total))
        for k in range(count):
            if sp["phyllo"] == "whorl":
                # pseudo-whorls of 4-5 at nodes along the shoot, one at its end
                per = 5
                whorls = max(1, round(count / per))
                node = min(k // per, whorls - 1)
                t = start + (1.0 - start) * (node + 1) / whorls
                around = (k % per) / per * 2.0 * math.pi + node * 0.7
            elif sp["phyllo"] == "opposite":
                pair = k // 2
                pairs = max(1, (count + 1) // 2)
                t = start + (1.0 - start) * (pair + 0.7) / pairs
                around = (k % 2) * math.pi + (pair % 2) * math.pi / 2.0
            else:
                t = start + (1.0 - start) * (k + 0.7) / count
                around = k * math.radians(137.5)
            t = min(t, 1.0)
            fi = t * n
            i0 = min(int(fi), n - 1)
            f = fi - i0
            p = tuple(tw[i0][c] * (1 - f) + tw[i0 + 1][c] * f for c in range(3))
            axis = norm(tuple(tw[i0 + 1][c] - tw[i0][c] for c in range(3)))
            side = norm(cross(axis, (0.0, 0.0, 1.0)))
            div = math.radians(42 + 28 * rng.random()) if sp["phyllo"] != "whorl" else math.radians(60 + 25 * rng.random())
            d = rot(axis, around, rot(side, div, axis))
            # the shoot holds its leaves in its plane, facing the light (the card's +z)
            if abs(d[2]) > 0.7:
                d = rot(axis, math.pi / 2.0, d)
            if V2:
                # (v2) every way round the twig in the card's plane (an upward lean kept), and never
                # down past the card's foot (a leaf cut by the card's edge)
                d = rot((0.0, 0.0, 1.0), (rng.random() - 0.5) * 2.0 * math.pi * 0.85, d)
                if d[1] < 0.0 and p[1] + d[1] * reach < 0.02 * h:
                    d = (d[0], -d[1], d[2])
            d = norm((d[0], d[1], d[2] * (0.55 if V2 else 0.15)))
            flipped = rng.random() < sp["flip"]
            up = (0.0, 0.0, -1.0 if flipped else 1.0)
            if V2:
                # (v2) each leaf rolled about its midrib on its own, and one in twelve lost
                up = rot(d, (rng.random() - 0.5) * math.radians(110), up)
                if rng.random() < 1.0 / 12.0:
                    continue
            x_ax = norm(cross(d, up))
            z_ax = cross(x_ax, d)
            size = lo + (hi - lo) * rng.random()
            size *= 1.0 - 0.3 * max(0.0, t - 0.85) / 0.15  # younger toward the tip
            leaves.append((p, (x_ax, d, z_ax), size, flipped))
    return [(t, r) for t, r, _ in twigs], leaves


def build_objects(sp, rng):
    twigs, leaves = spray(sp, rng)
    # leaf mesh (all leaves, one object), its face attribute `leaf_rand`, UVs per leaf
    lv, lf, luv, lrand = [], [], [], []
    for p, (xa, ya, za), length, flipped in leaves:
        pet = sp["petiole"]
        verts, faces, uvs = blade(sp, length, rng)
        base = len(lv)
        r = rng.random()
        for (x, y, z) in verts:
            y2 = y + pet
            lv.append((p[0] + xa[0] * x + ya[0] * y2 + za[0] * z, p[1] + xa[1] * x + ya[1] * y2 + za[1] * z, p[2] + xa[2] * x + ya[2] * y2 + za[2] * z))
        luv.extend(uvs)
        for f in faces:
            lf.append(tuple(base + i for i in f))
            lrand.append(r)
    leaf_mesh = bpy.data.meshes.new(sp["key"] + "-leaves")
    leaf_mesh.from_pydata(lv, [], lf)
    uvl = leaf_mesh.uv_layers.new(name="UVMap")
    for poly in leaf_mesh.polygons:
        for li in poly.loop_indices:
            vi = leaf_mesh.loops[li].vertex_index
            uvl.data[li].uv = luv[vi]
    attr = leaf_mesh.attributes.new("leaf_rand", "FLOAT", "FACE")
    for i, r in enumerate(lrand):
        attr.data[i].value = r
    leaf_mesh.update()
    leaf_obj = bpy.data.objects.new(sp["key"] + "-leaves", leaf_mesh)
    bpy.context.scene.collection.objects.link(leaf_obj)
    # twigs and petioles as tubes
    tv, tf = [], []

    def tube(pts, r0, r1, sides=6):
        base = len(tv)
        for i, p in enumerate(pts):
            t = i / (len(pts) - 1)
            r = r0 + (r1 - r0) * t
            a = norm(tuple(pts[min(i + 1, len(pts) - 1)][c] - pts[max(i - 1, 0)][c] for c in range(3)))
            u = norm(cross(a, (0.0, 0.0, 1.0)) if abs(a[2]) < 0.9 else cross(a, (1.0, 0.0, 0.0)))
            v = cross(a, u)
            for k in range(sides):
                ang = 2 * math.pi * k / sides
                tv.append(tuple(p[c] + (u[c] * math.cos(ang) + v[c] * math.sin(ang)) * r for c in range(3)))
        for i in range(len(pts) - 1):
            for k in range(sides):
                a0 = base + i * sides + k
                b0 = base + i * sides + (k + 1) % sides
                tf.append((a0, b0, b0 + sides, a0 + sides))

    for pts, r in twigs:
        tube(pts, r, r * 0.45)
    for p, (xa, ya, za), length, flipped in leaves:
        pet = sp["petiole"]
        tube([p, tuple(p[c] + ya[c] * pet for c in range(3))], 0.0016, 0.0012, 4)
    twig_mesh = bpy.data.meshes.new(sp["key"] + "-twigs")
    twig_mesh.from_pydata(tv, [], tf)
    twig_mesh.update()
    twig_obj = bpy.data.objects.new(sp["key"] + "-twigs", twig_mesh)
    bpy.context.scene.collection.objects.link(twig_obj)
    # fit the spray inside the card (its stem stays at the bottom centre)
    w, h = sp["card"]
    xs = [v[0] for v in lv + tv]
    ys = [v[1] for v in lv + tv]
    margin = 0.03
    fit = min(1.0, (w / 2 - margin * w) / max(max(abs(x) for x in xs), 1e-6), (h - margin * h) / max(max(ys), 1e-6))
    for o in (leaf_obj, twig_obj):
        o.scale = (fit, fit, fit)
    return leaf_obj, twig_obj, fit, len(leaves)


# ---------------------------------------------------------------------------
# materials: one emission graph per pass (the camera ray reads the value directly)
# ---------------------------------------------------------------------------

def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


def leaf_material(sp, mode):
    m = bpy.data.materials.new(f"{sp['key']}-{mode}")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    rnd = nt.nodes.new("ShaderNodeAttribute")
    rnd.attribute_type = "GEOMETRY"
    rnd.attribute_name = "leaf_rand"

    def math_node(op, a, b=None, clamp=False):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                nt.links.new(x, n.inputs[i])
        return n.outputs[0]

    across = sep.outputs["X"]
    along = sep.outputs["Y"]
    # veins: the midrib, and pinnate secondaries (palmate primaries for the plane)
    mid = math_node("POWER", math_node("ABSOLUTE", across), 1.0)
    midrib = math_node("SUBTRACT", 1.0, math_node("MULTIPLY", mid, 22.0), clamp=True)
    if sp["shape"] == "palmate":
        ang = math_node("ARCTAN2", across, math_node("SUBTRACT", along, 0.12))
        prim = math_node("SUBTRACT", 1.0, math_node("MULTIPLY", math_node("ABSOLUTE", math_node("SINE", math_node("MULTIPLY", ang, 2.6))), 9.0), clamp=True)
        midrib = math_node("MAXIMUM", midrib, prim)
    sec_phase = math_node("ADD", math_node("MULTIPLY", along, 11.0), math_node("MULTIPLY", math_node("ABSOLUTE", across), -4.0))
    sec = math_node("SUBTRACT", 1.0, math_node("MULTIPLY", math_node("ABSOLUTE", math_node("SINE", math_node("MULTIPLY", sec_phase, math.pi))), 6.0), clamp=True)
    sec = math_node("MULTIPLY", sec, math_node("SUBTRACT", 1.0, math_node("ABSOLUTE", across), clamp=True))
    vein = math_node("MAXIMUM", midrib, math_node("MULTIPLY", sec, 0.55))
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 260.0
    noise.inputs["Detail"].default_value = 3.0
    back = geo.outputs["Backfacing"]
    if mode == "albedo":
        up = node(nt, "ShaderNodeRGB")
        up.outputs[0].default_value = (*sp["upper"], 1.0)
        lo = node(nt, "ShaderNodeRGB")
        lo.outputs[0].default_value = (*sp["lower"], 1.0)
        face = nt.nodes.new("ShaderNodeMix")
        face.data_type = "RGBA"
        nt.links.new(back, face.inputs["Factor"])
        nt.links.new(up.outputs[0], face.inputs[6])
        nt.links.new(lo.outputs[0], face.inputs[7])
        # each leaf its own tone (+-9 %), the veins paler and yellower, a fine mottle
        tone = math_node("ADD", 0.8, math_node("MULTIPLY", rnd.outputs["Fac"], 0.4)) if V2 else math_node("ADD", 0.91, math_node("MULTIPLY", rnd.outputs["Fac"], 0.18))
        mottle = math_node("ADD", 0.95, math_node("MULTIPLY", noise.outputs["Fac"], 0.10))
        k = math_node("MULTIPLY", tone, mottle)
        scaled = nt.nodes.new("ShaderNodeMix")
        scaled.data_type = "RGBA"
        scaled.blend_type = "MULTIPLY"
        scaled.inputs["Factor"].default_value = 1.0
        nt.links.new(face.outputs[2], scaled.inputs[6])
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        for c in "XYZ":
            nt.links.new(k, comb.inputs[c])
        nt.links.new(comb.outputs[0], scaled.inputs[7])
        leafc = scaled.outputs[2]
        if V2:
            # (v2) one leaf in seven older or sun-yellowed (a second draw from the leaf's own seed)
            r2 = math_node("FRACT", math_node("MULTIPLY", rnd.outputs["Fac"], 7.31))
            yf = math_node("MULTIPLY", math_node("GREATER_THAN", r2, 0.86), 0.6)
            yel = nt.nodes.new("ShaderNodeMix")
            yel.data_type = "RGBA"
            yel.blend_type = "MULTIPLY"
            nt.links.new(yf, yel.inputs["Factor"])
            nt.links.new(leafc, yel.inputs[6])
            yel.inputs[7].default_value = (1.14, 1.06, 0.74, 1.0)
            leafc = yel.outputs[2]
        veined = nt.nodes.new("ShaderNodeMix")
        veined.data_type = "RGBA"
        nt.links.new(math_node("MULTIPLY", vein, 0.35), veined.inputs["Factor"])
        nt.links.new(leafc, veined.inputs[6])
        vc = node(nt, "ShaderNodeRGB")
        vc.outputs[0].default_value = (sp["upper"][0] * 1.9, sp["upper"][1] * 1.55, sp["upper"][2] * 1.2, 1.0)
        nt.links.new(vc.outputs[0], veined.inputs[7])
        nt.links.new(veined.outputs[2], emit.inputs["Color"])
    elif mode == "normal":
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.6
        bump.inputs["Distance"].default_value = 0.0006
        height = math_node("ADD", math_node("MULTIPLY", vein, 1.0), math_node("MULTIPLY", noise.outputs["Fac"], 0.15))
        nt.links.new(height, bump.inputs["Height"])
        enc = nt.nodes.new("ShaderNodeVectorMath")
        enc.operation = "MULTIPLY_ADD"
        nt.links.new(bump.outputs["Normal"], enc.inputs[0])
        enc.inputs[1].default_value = (0.5, 0.5, 0.5)
        enc.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(enc.outputs[0], emit.inputs["Color"])
    elif mode == "aux":
        # R lower-face share, G roughness, B thickness (packed again into the orm file)
        r_up, r_lo = sp["rough"]
        rough = nt.nodes.new("ShaderNodeMix")
        rough.data_type = "FLOAT"
        nt.links.new(back, rough.inputs["Factor"])
        rough.inputs[2].default_value = r_up
        rough.inputs[3].default_value = r_lo
        rough_v = math_node("ADD", rough.outputs[0], math_node("MULTIPLY", math_node("SUBTRACT", rnd.outputs["Fac"], 0.5), 0.08))
        rough_v = math_node("ADD", rough_v, math_node("MULTIPLY", vein, 0.08))
        thick = math_node("MULTIPLY", sp["thick_mm"] / 0.6, math_node("ADD", 1.0, math_node("MULTIPLY", vein, 1.2)), clamp=True)
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(back, comb.inputs["X"])
        nt.links.new(rough_v, comb.inputs["Y"])
        nt.links.new(thick, comb.inputs["Z"])
        nt.links.new(comb.outputs[0], emit.inputs["Color"])
    elif mode == "ao":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.04
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    return m


def twig_material(sp, mode):
    m = bpy.data.materials.new(f"{sp['key']}-twig-{mode}")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    if mode == "albedo":
        emit.inputs["Color"].default_value = (*sp["twig_col"], 1.0)
    elif mode == "normal":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        enc = nt.nodes.new("ShaderNodeVectorMath")
        enc.operation = "MULTIPLY_ADD"
        nt.links.new(geo.outputs["Normal"], enc.inputs[0])
        enc.inputs[1].default_value = (0.5, 0.5, 0.5)
        enc.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(enc.outputs[0], emit.inputs["Color"])
    elif mode == "aux":
        emit.inputs["Color"].default_value = (0.0, 0.85, 1.0, 1.0)  # wood: no lower face, rough, opaque
    elif mode == "ao":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.04
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    return m


# ---------------------------------------------------------------------------
# rendering and images
# ---------------------------------------------------------------------------

def setup_scene(tmp):
    sc = bpy.context.scene
    try:
        sc.render.engine = "CYCLES"
    except TypeError as e:
        raise SystemExit(f"Cycles not available: {e}")
    sc.cycles.device = "CPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.seed = SEED
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 0
    sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    sc.cycles.filter_width = 1.5
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.resolution_percentage = 100
    world = bpy.data.worlds.new("black")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Strength"].default_value = 0.0
    sc.world = world
    cam_data = bpy.data.cameras.new("card")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("card", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam


def render(sc, path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[::-1]  # rows top first
    bpy.data.images.remove(img)
    os.remove(path)
    return px


def unpremultiply(px):
    a = px[..., 3:4]
    rgb = np.where(a > 1e-6, px[..., :3] / np.maximum(a, 1e-6), 0.0)
    return np.concatenate([rgb, a], axis=-1)


def box(px, k):
    h, w, c = px.shape
    return px.reshape(h // k, k, w // k, k, c).mean(axis=(1, 3))


def box_colour(px, k):
    """Downsample by k, colour weighted by coverage (premultiplied average), alpha averaged."""
    a = px[..., 3:4]
    pre = np.concatenate([px[..., :3] * a, a], axis=-1)
    s = box(pre, k)
    rgb = np.where(s[..., 3:4] > 1e-6, s[..., :3] / np.maximum(s[..., 3:4], 1e-6), 0.0)
    return np.concatenate([rgb, s[..., 3:4]], axis=-1)


def dilate(rgb, alpha, steps=24):
    """Spread the leaves' values into the empty texels around them (so the mips keep leaf
    colour at the edges, not black)."""
    filled = alpha > 1e-3
    out = rgb.copy()
    for _ in range(steps):
        if filled.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(filled.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s = np.roll(np.roll(out, dy, 0), dx, 1)
            f = np.roll(np.roll(filled, dy, 0), dx, 1)
            acc += s * f[..., None]
            cnt += f
        grow = (~filled) & (cnt > 0)
        out[grow] = acc[grow] / cnt[grow][..., None]
        filled = filled | grow
    return out


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def write_png(path, rgba8):
    """A plain RGBA8 PNG (no metadata, fixed zlib level: the same bytes for the same pixels)."""
    h, w, _ = rgba8.shape
    raw = b"".join(b"\x00" + rgba8[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
    return hashlib.sha256(png).hexdigest()


def to8(x):
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if V2:
        for sp in SPECIES:
            sp["card"] = (round(sp["card"][0] * V2_CARD_SCALE, 4), round(sp["card"][1] * V2_CARD_SCALE, 4))
            sp["leaves"] = max(4, round(sp["leaves"] * V2_LEAF_SHARE))
    out_dir = "public/assets/vegetation/arbor"
    if "--out" in argv:
        out_dir = argv[argv.index("--out") + 1]
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, ".bake-tmp")
    os.makedirs(tmp, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc, cam = setup_scene(tmp)
    albedo_atlas = np.zeros((ROWS * TILE, COLS * TILE, 4))
    normal_atlas = np.zeros((ROWS * AUX, COLS * AUX, 4))
    orm_atlas = np.zeros((ROWS * AUX, COLS * AUX, 4))
    records = {}
    for si, sp in enumerate(SPECIES):
        col, row = si % COLS, si // COLS
        w, h = sp["card"]
        card_w_px = TILE // 2
        stats = []
        for var in range(2):
            rng = random.Random(f"{SEED}:{sp['key']}:{var}")
            for o in list(bpy.data.objects):
                if o.type == "MESH":
                    bpy.data.objects.remove(o, do_unlink=True)
            leaf_obj, twig_obj, fit, count = build_objects(sp, rng)
            # the camera frames the card: x -w/2..w/2, y 0..h, looking down -z
            cam.location = (0.0, h / 2.0, 1.0)
            cam.rotation_euler = (0.0, 0.0, 0.0)
            cam.data.ortho_scale = max(w, h)
            cam.data.clip_start = 0.01
            cam.data.clip_end = 3.0
            sc.render.resolution_x = card_w_px * SUPER
            sc.render.resolution_y = TILE * SUPER
            passes = {}
            for mode in ("albedo", "normal", "aux", "ao"):
                leaf_obj.data.materials.clear()
                leaf_obj.data.materials.append(leaf_material(sp, mode))
                twig_obj.data.materials.clear()
                twig_obj.data.materials.append(twig_material(sp, mode))
                passes[mode] = unpremultiply(render(sc, os.path.join(tmp, f"{sp['key']}-{var}-{mode}.exr")))
            alpha_hi = passes["albedo"][..., 3]
            # albedo: 2x down, the colour weighted by coverage, dilated into the gaps
            alb = box_colour(passes["albedo"], SUPER)
            alb_rgb = dilate(alb[..., :3], alb[..., 3])
            x0 = col * TILE + var * card_w_px
            albedo_atlas[row * TILE:(row + 1) * TILE, x0:x0 + card_w_px, :3] = alb_rgb
            albedo_atlas[row * TILE:(row + 1) * TILE, x0:x0 + card_w_px, 3] = alb[..., 3]
            # aux maps: 4x down from the render, normals renormalised
            k = SUPER * TILE // AUX
            a_aux = box(alpha_hi[..., None], k)[..., 0]
            nrm = box_colour(passes["normal"], k)[..., :3] * 2.0 - 1.0
            nrm[..., 2] = np.abs(nrm[..., 2])
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
            nrm = dilate(nrm, a_aux)
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
            aux = dilate(box_colour(passes["aux"], k)[..., :3], a_aux)
            ao = dilate(box_colour(passes["ao"], k)[..., :1], a_aux)
            ax0 = col * AUX + var * (AUX // 2)
            normal_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, :3] = nrm * 0.5 + 0.5
            normal_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, 3] = np.clip(ao[..., 0], 0.0, 1.0)
            orm_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, 0] = aux[..., 0]
            orm_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, 1] = aux[..., 1]
            orm_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, 2] = 0.0
            orm_atlas[row * AUX:(row + 1) * AUX, ax0:ax0 + AUX // 2, 3] = aux[..., 2]
            opaque = alb[..., 3] >= ALPHA_TEST
            mean = alb[..., :3][opaque].mean(axis=0) if opaque.any() else np.zeros(3)
            stats.append({"opaque": float(opaque.mean()), "mean": mean.tolist(), "fit": fit, "leaves": count})
        records[sp["key"]] = {
            "tile": si,
            "latin": sp["latin"],
            "genus": sp["genus"],
            "cardM": list(sp["card"]),
            "leafLengthM": list(sp["leaf_m"]),
            "leavesPerCard": [s["leaves"] for s in stats],
            "sprayFit": [round(s["fit"], 4) for s in stats],
            "opaqueFraction": [round(s["opaque"], 4) for s in stats],
            "meanAlbedoLinear": [[round(c, 5) for c in s["mean"]] for s in stats],
            "upperLinear": list(sp["upper"]),
            "lowerLinear": list(sp["lower"]),
            "upperY": round(luminance(sp["upper"]), 4),
            "lowerY": round(luminance(sp["lower"]), 4),
            "roughness": list(sp["rough"]),
            "thicknessMm": sp["thick_mm"],
            "transmission": sp["t_scale"],
            "sources": sp["sources"],
        }
    os.rmdir(tmp)
    files = {}
    a8 = np.concatenate([to8(srgb_encode(albedo_atlas[..., :3])), to8(albedo_atlas[..., 3:4])], axis=-1)
    for name, img in (("albedo", a8), ("normal", to8(normal_atlas)), ("orm", to8(orm_atlas))):
        fname = f"arbor-cards-{name}-{SUFFIX}.png"
        files[name] = {"file": fname, "sha256": write_png(os.path.join(out_dir, fname), img), "width": int(img.shape[1]), "height": int(img.shape[0])}
    script = os.path.abspath(__file__) if "__file__" in globals() else sys.argv[sys.argv.index("--python") + 1]
    with open(script, "rb") as f:
        script_sha = hashlib.sha256(f.read()).hexdigest()
    prov = {
        "version": VERSION,
        "generator": "scripts/vegetation/bake-twig-cards.py",
        "generatorSha256": script_sha,
        "blender": bpy.app.version_string,
        "engine": "CYCLES (CPU)",
        "samples": SAMPLES,
        "seed": SEED,
        "licence": "CC0-1.0 (procedural; made by the generator above from no outside image or model)",
        "layout": {"tile": TILE, "auxTile": AUX, "cols": COLS, "rows": ROWS, "cardsPerTile": 2,
                   "card": "a tile's left half is card 0, its right half card 1; a card's stem at its bottom centre, its tip up"},
        "channels": {
            "albedo": "sRGB albedo of the face the camera sees; alpha the leaf mask (straight)",
            "normal": "RGB the card-frame shading normal (x right, y up the card, z out; OpenGL, 0.5 + 0.5 n); A the leaves' ambient occlusion (Cycles AO, 4 cm)",
            "orm": "R the lower face's share; G roughness; B metalness (0); A thickness (1 = 0.6 mm)",
        },
        "colourReference": {
            "colorchecker_foliage": {"srgb8": [87, 108, 67], "linear": [0.0953, 0.1499, 0.0561], "Y": 0.133, "source": "X-Rite ColorChecker Classic, foliage patch"},
            "lopex93": {"visibleReflectanceUpperFace": [0.07, 0.11], "source": "Hosgood, Jacquemoud et al. 1995, Leaf Optical Properties EXperiment 93 (LOPEX93), JRC EUR 16095 EN"},
            "rule": "each species keeps the foliage patch's chromaticity, its upper-face luminance inside the LOPEX93 range by its cited description; these are modelling values bounded by those measurements",
        },
        "alphaTest": ALPHA_TEST,
        "files": files,
        "species": records,
    }
    with open(os.path.join(out_dir, f"arbor-cards-{SUFFIX}.provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)
        f.write("\n")
    print(json.dumps({k: (v["opaqueFraction"], v["sprayFit"]) for k, v in records.items()}))


main()

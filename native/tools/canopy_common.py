"""What the crown extractors share (build-park-canopy.py, build-park-trees.py):
file digests and reading, rings as rasterio shapes, and crowns from a grid of
heights above ground.
"""

import gzip
import hashlib
import json

import numpy as np


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_gzip(file):
    with gzip.open(file, "rt") as stream:
        return json.load(stream)


def polygon(outer, holes=()):
    return {
        "type": "Polygon",
        "coordinates": [
            list(zip(ring[::2], ring[1::2])) + [(ring[0], ring[1])]
            for ring in (outer, *holes)
        ],
    }


def faulted_patches(heights, floor, cap, cells):
    """Where the height map cannot be trusted: the connected patches over `floor`
    that hold `cells` or more cells over `cap`, a height nothing grows to (a
    mast or a bird is a few cells; a wrong ground under a ravine is many).
    """
    from scipy import ndimage

    labels, count = ndimage.label(heights > floor, structure=np.ones((3, 3)))
    bad = np.bincount(labels[heights > cap], minlength=count + 1) >= cells
    bad[0] = False
    return bad[labels]


def ground_roughness(ground):
    """How broken the bare ground is (m): the rms, over five cells, of its height
    less its own five-cell mean. An even slope reads 0; a rock face, whose edges
    stand in a height-above-ground map as crowns do, does not.
    """
    from scipy import ndimage

    left = ground - ndimage.uniform_filter(ground, 5)
    return np.sqrt(np.maximum(ndimage.uniform_filter(left * left, 5), 0))


def find_crowns(heights, eligible, cell, rules):
    """Every crown of `heights` (metres over ground, square cells of `cell` m)
    within `eligible`. A top is the highest smoothed cell within a window that
    grows with its height; crowns are grown downhill from the tops to
    `base_fraction` of the top (the fraction eo-hills cook trees uses, so the
    crown radius is measured the same way as the laser trees'). Returns (row, col, height_m, crown_r_m):
    the position is the crown's centroid in cells (cell centres at .5), the
    radius that of a circle of the crown's area.
    """
    from scipy import ndimage
    from skimage.segmentation import watershed

    canopy = eligible & (heights >= rules["min_raised_m"])
    smooth = ndimage.gaussian_filter(
        np.where(canopy, heights, 0).astype("float32"), sigma=rules["smooth_m"] / cell
    )
    local = (
        canopy
        & (heights >= rules["min_tree_m"])
        & (smooth == ndimage.maximum_filter(smooth, size=3))
    )
    rows, cols = np.nonzero(local)
    order = np.argsort(-smooth[rows, cols], kind="stable")
    taken = np.zeros(heights.shape, dtype=bool)
    markers = np.zeros(heights.shape, dtype="int32")
    count = 0
    for r, c, h in zip(rows[order], cols[order], heights[rows, cols][order]):
        if taken[r, c]:
            continue
        count += 1
        markers[r, c] = count
        reach = min(
            max(rules["window_base_m"] + rules["window_per_m"] * h, rules["window_min_m"]),
            rules["window_max_m"],
        )
        k = int(reach / cell)
        r0, c0 = max(r - k, 0), max(c - k, 0)
        window = taken[r0 : r + k + 1, c0 : c + k + 1]
        yy, xx = np.ogrid[r0 - r : r0 - r + window.shape[0], c0 - c : c0 - c + window.shape[1]]
        window |= (yy * yy + xx * xx) * cell * cell <= reach * reach
        taken[r, c] = True
    if not count:
        return []
    labels = watershed(-smooth, markers, mask=canopy)
    out = []
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        cells = labels[region] == index
        z = heights[region]
        top = float(z[cells].max())
        cells &= z >= rules["base_fraction"] * top
        area = float(cells.sum()) * cell * cell
        if top < rules["min_tree_m"] or area < rules["min_crown_m2"]:
            continue
        rr, cc = np.nonzero(cells)
        # A roof, a deck or a clipped hedge is a plane; a crown is not.
        if len(rr) >= rules["plane_cells"]:
            a = np.column_stack([rr, cc, np.ones(len(rr))])
            v = z[rr, cc]
            squares = np.linalg.lstsq(a, v, rcond=None)[1]
            if len(squares) and np.sqrt(squares[0] / len(v)) < rules["plane_rms_m"]:
                continue
        # A mast or a lamp post stands tall on almost no area.
        if area <= rules["mast_area_m2"] and top >= rules["mast_height_m"]:
            continue
        weight = z[rr, cc]
        out.append(
            (
                region[0].start + float(np.average(rr, weights=weight)) + 0.5,
                region[1].start + float(np.average(cc, weights=weight)) + 0.5,
                top,
                float(np.sqrt(area / np.pi)),
            )
        )
    return out


# The windows and the smoothing are set against the laser clouds (the crown
# counts of a 1 m grid; a 2 m map finds about four of five).
# Under 4 m on the open hills most of the map's tops are rock, slope or fence
# (30-50 % of those under 5 m had vegetation in the cloud): none is kept.
RULES = {
    "min_raised_m": 2.0,
    "min_tree_m": 4.0,
    "smooth_m": 0.3,
    "window_base_m": 1.0,
    "window_per_m": 0.1,
    "window_min_m": 1.5,
    "window_max_m": 5.0,
    "base_fraction": 0.3,
    "min_crown_m2": 8.0,
    "plane_cells": 6,
    "plane_rms_m": 0.35,
    "mast_area_m2": 8.0,
    "mast_height_m": 12.0,
}

# A top this low on ground this rough is rock (`ground_roughness`; only where a
# ground model is given). Against the laser clouds of eight parks it takes out
# about half the tops with no vegetation under them and 2 % of those with.
ROUGH = {"rough_ground_m": 0.6, "rough_max_height_m": 15.0}

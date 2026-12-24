#!/usr/bin/env python3
"""Every mapped green's trees, measured from a height-above-ground map
(`--measured-canopy`; eo-app props/lidar_trees.rs reads the file). One rule for
any city: what is particular to one is in its JSON file
(native/tools/data/park-trees-sf.json): the height map, the greens, the
footprints, the places other surveys already draw, the species mixes.

Run with Python 3.12, numpy 2.2.6, rasterio 1.4.3, scipy 1.15.3 and
scikit-image 0.25.2. The height map stays outside Git.

The output is eo-hills `trees`' EOHT, gzipped, with a species mix per area in
the header, and a NOTICE beside it.
"""

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.spatial import cKDTree

from canopy_common import RULES, digest, find_crowns, polygon, read_gzip

ROOT = Path(__file__).resolve().parents[2]
CELL_M = 2.0
# Greens are grown by this much before crowns are found, so a crown on a
# green's edge keeps its whole area; only a top inside a green is kept.
MARGIN_M = 16.0
# Taller than this is a mast, a bird or a fault (eo-hills cook trees MAX_TREE_M).
MAX_HEIGHT_M = 60.0
# A footprint is grown by this: the roof's edge cell is not a tree.
BUILT_CLEAR_CELLS = 1
# A crown this near a street tree the city lists is that tree: its own radius,
# held between these.
STREET_NEAR_M = (2.0, 4.0)
# Positions and sizes are stored to this step (metres): finer than the map, and
# it halves the gzipped file.
STEP_M = 0.25


def street_positions(files, frame):
    """The city list's trees, plan metres: sf-tree-sizes (columns x, z in
    decimetres) or a flat `trees.data` table of the same."""
    out = []
    for file in files:
        inventory = read_gzip(file)
        if "trees" in inventory:
            trees = inventory["trees"]
            table = np.asarray(trees["data"], dtype=float).reshape(-1, trees["stride"])
            out.append(table[:, :2] / 10)
        else:
            meta = inventory.get("meta", {}).get("frame")
            if isinstance(meta, dict) and abs(meta["centerLat"] - frame["lat"]) > 1e-9:
                raise ValueError(f"{file}: a different frame")
            out.append(np.column_stack([inventory["x"], inventory["z"]]).astype(float) / 10)
    return np.concatenate(out) if out else np.zeros((0, 2))


def footprint_rings(files):
    rings = []
    for file in files:
        city = read_gzip(file)
        for group in ("detailBuildings", "coarseBuildings"):
            rings += [b["points"] for b in city.get(group, []) if len(b.get("points", [])) >= 6]
    return rings


def quantise(value):
    return round(value / STEP_M) * STEP_M


def build(city, root, out, heights_file=None, rules=RULES):
    frame = city["frame"]
    mx, mz = frame["metres_per_degree_lon"], frame["metres_per_degree_lat"]
    greens_file = root / city["greens"]
    footprint_files = [root / f for f in city.get("footprints", [])]
    street_files = [root / f for f in city.get("street_trees", [])]
    heights_file = Path(heights_file) if heights_file else root / city["heights"]["path"]
    data = read_gzip(greens_file)
    kinds = set(city["green_kinds"])
    greens = [g for g in data["greens"] if g["kind"] in kinds and len(g["polygon"]) >= 6]
    if not greens:
        raise ValueError("no greens of the listed kinds")
    points = np.concatenate([np.asarray(g["polygon"], dtype=float).reshape(-1, 2) for g in greens])
    low = np.floor((points.min(0) - 2 * MARGIN_M) / CELL_M) * CELL_M
    high = np.ceil((points.max(0) + 2 * MARGIN_M) / CELL_M) * CELL_M
    shape = (int((high[1] - low[1]) / CELL_M), int((high[0] - low[0]) / CELL_M))
    metre_grid = Affine(CELL_M, 0, low[0], 0, CELL_M, low[1])
    degrees = Affine(1 / mx, 0, frame["lon"], 0, -1 / mz, frame["lat"]) * metre_grid
    heights = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(heights_file) as ds:
        reproject(
            rasterio.band(ds, 1),
            heights,
            dst_transform=degrees,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    known = np.isfinite(heights)
    heights = np.where(known, np.maximum(heights, 0), 0).astype("float32")

    def window(rings):
        """The cells of a ring's box, and its polygon rasterised there."""
        outer, holes = rings
        xy = np.asarray(outer, dtype=float).reshape(-1, 2)
        c0 = np.clip(((xy.min(0) - low) // CELL_M).astype(int), 0, [shape[1] - 1, shape[0] - 1])
        c1 = np.clip(((xy.max(0) - low) // CELL_M).astype(int) + 1, 1, [shape[1], shape[0]])
        box = (slice(c0[1], c1[1]), slice(c0[0], c1[0]))
        mask = rasterize(
            [polygon(outer, holes)],
            out_shape=(c1[1] - c0[1], c1[0] - c0[0]),
            transform=metre_grid * Affine.translation(c0[0], c0[1]),
            dtype="uint8",
        ).astype(bool)
        return box, mask

    def stamp(target, rings, value):
        box, mask = window(rings)
        target[box][mask] = value

    surveyed_ids = set(city.get("surveyed_elsewhere", []))
    surveyed = np.zeros(shape, dtype=bool)
    for g in data["greens"]:
        if g["id"] in surveyed_ids:
            stamp(surveyed, (g["polygon"], g["holes"]), True)

    species = set(city["species"])
    parks = city["parks"]
    for entry in [city["default"], *parks]:
        unknown = set(entry["mix"]) - species
        if unknown or not sum(entry["mix"].values()) > 0:
            raise ValueError(f"bad species mix {entry.get('name', 'default')}: {sorted(unknown)}")
    park_of = {green: i + 1 for i, park in enumerate(parks) for green in park["greens"]}
    kept = []
    for g in greens:
        box, mask = window((g["polygon"], g["holes"]))
        cells = max(mask.sum(), 1)
        if g["id"] in surveyed_ids or surveyed[box][mask].sum() > 0.5 * cells:
            continue
        # A green the height map does not cover keeps the grid's trees.
        if known[box][mask].sum() < 0.9 * cells:
            continue
        kept.append(g)
    # area + 1 per cell: the named parks over the rest, so a lawn or a garden
    # mapped inside a park takes the park's mix.
    areas = np.zeros(shape, dtype="int16")
    for g in sorted(kept, key=lambda g: g["id"] in park_of):
        stamp(areas, (g["polygon"], g["holes"]), park_of.get(g["id"], 0) + 1)
    inside = areas > 0

    built = np.zeros(shape, dtype=bool)
    footprints = 0
    for ring in footprint_rings(footprint_files):
        stamp(built, (ring, []), True)
        footprints += 1
    if footprints:
        built = ndimage.binary_dilation(built, iterations=BUILT_CLEAR_CELLS)
    for water in data.get("water", []):
        if water.get("kind") != "beach" and len(water["polygon"]) >= 6:
            stamp(built, (water["polygon"], water.get("holes", [])), True)
    bare = np.zeros(shape, dtype=bool)
    for g in data["greens"]:
        if g["kind"] in city.get("no_crowns_on", []) and len(g["polygon"]) >= 6:
            stamp(bare, (g["polygon"], g["holes"]), True)

    near = ndimage.binary_dilation(inside, iterations=int(MARGIN_M / CELL_M))
    eligible = near & ~built & ~bare & ~surveyed & (heights <= MAX_HEIGHT_M)
    crowns = find_crowns(heights, eligible, CELL_M, rules)

    street = street_positions(street_files, frame)
    street_tree = cKDTree(street) if len(street) else None
    records = []
    street_left = 0
    for row, col, height, radius in crowns:
        x, z = quantise(low[0] + col * CELL_M), quantise(low[1] + row * CELL_M)
        ci, ri = int((x - low[0]) // CELL_M), int((z - low[1]) // CELL_M)
        if not (0 <= ri < shape[0] and 0 <= ci < shape[1]):
            continue
        if not inside[ri, ci] or built[ri, ci] or bare[ri, ci]:
            continue
        reach = min(max(radius, STREET_NEAR_M[0]), STREET_NEAR_M[1])
        if street_tree is not None and street_tree.query((x, z))[0] <= reach:
            street_left += 1
            continue
        records.append((x, z, quantise(height), quantise(radius), int(areas[ri, ci]) - 1))
    records.sort(key=lambda r: (r[4], r[1] // 64, r[0] // 64, r[1], r[0]))

    rings = [[] for _ in range(len(parks) + 1)]
    ids = [[] for _ in range(len(parks) + 1)]
    for g in kept:
        k = park_of.get(g["id"], 0)
        # the source's own precision: the engine rasterises these rings by the same cell-centre rule
        xy = np.round(np.asarray(g["polygon"], dtype=float).reshape(-1, 2), 2)
        rings[k].append(xy.tolist())
        ids[k].append(g["id"])
    entries = [{"name": "default", **city["default"]}, *parks]
    header_areas = [
        {
            "name": entry["name"],
            "label": entry["name"],
            "greens": ids[k] if k else [],
            "rings": rings[k],
            "mix": entry["mix"],
        }
        for k, entry in enumerate(entries)
    ]
    inputs = [greens_file, *footprint_files, *street_files]
    hashes = {str(f.relative_to(root)): digest(f) for f in inputs}
    heights_hash = digest(heights_file)
    header = {
        "format": "f32x5-u16x2-records",
        "record_bytes": 24,
        "generator": "native/tools/build-park-trees.py",
        "plan": "surveyed",
        "source": city["heights"]["credit"],
        "source_url": city["heights"]["url"],
        "licence": "ODbL-1.0 (derived database); height map CC-BY-4.0",
        "attribution": f"{city['heights']['credit']} {city['greens_credit']}",
        "params": {**rules, "cell_m": CELL_M, "margin_m": MARGIN_M, "max_height_m": MAX_HEIGHT_M, "step_m": STEP_M},
        "city_files": hashes,
        "areas": header_areas,
        "trees": len(records),
    }
    text = json.dumps(header, separators=(",", ":")).encode()
    payload = b"".join(
        [b"EOHT", struct.pack("<II", 1, len(text)), text]
        + [struct.pack("<5fHH", x, z, h, r, 0.0, area, 0) for x, z, h, r, area in records]
    )
    out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))

    table = np.array([r[2:5] for r in records]) if records else np.zeros((0, 3))
    counts = []
    for k, entry in enumerate(entries):
        mine = table[table[:, 2] == k] if len(table) else table
        h = np.percentile(mine[:, 0], [10, 50, 90]) if len(mine) else [0, 0, 0]
        counts.append(
            f"  {entry['name']}: {len(mine)} trees, height p10/p50/p90 {h[0]:.1f}/{h[1]:.1f}/{h[2]:.1f} m"
        )
    cited = "\n".join(
        f"  {entry['name']}{' (INFERRED)' if entry.get('inferred') else ''}: "
        f"{', '.join(entry.get('sources', [])) or 'none'}. {entry.get('note', '')}"
        for entry in entries
    )
    sources = "\n".join(
        f"  {key}: {value['address']}\n    {value['says']}"
        for key, value in city.get("sources", {}).items()
    )
    local = "\n".join(f"  {name} SHA-256 {sha}" for name, sha in hashes.items())
    notice = out.with_name(out.name.split(".")[0] + ".NOTICE.txt")
    notice.write_text(f"""{city['city']}: the trees of the mapped greens, measured

{city['heights']['credit']}
{city['heights']['url']}
Retrieved {city['heights'].get('retrieved', 'date not recorded')}.
{heights_file.name} SHA-256 {heights_hash}

{city['greens_credit']}

Inputs:
{local}

Builder: native/tools/build-park-trees.py (with native/tools/canopy_common.py). The height
map is resampled to {CELL_M:g} m on the city's plan. Footprints (grown {BUILT_CLEAR_CELLS} cell), water,
mapped {', '.join(city.get('no_crowns_on', [])) or 'nothing'} and returns over {MAX_HEIGHT_M:g} m are left out; so are the greens another survey draws
({', '.join(sorted(surveyed_ids)) or 'none'}). Tops are local maxima in a window of
{rules['window_base_m']:g} m + {rules['window_per_m']:g} of the height ({rules['window_min_m']:g}-{rules['window_max_m']:g} m), crowns grow downhill to
{rules['base_fraction']:g} of their top; nothing under {rules['min_tree_m']:g} m or {rules['min_crown_m2']:g} m2 is a tree; a flat (planar) patch is a roof or a deck, a tall
patch of {rules['mast_area_m2']:g} m2 a mast. Kept: the tops inside a green. A crown within its radius
({STREET_NEAR_M[0]:g}-{STREET_NEAR_M[1]:g} m) of a listed street tree is left to that tree ({street_left} of them).
Positions, heights and radii are to {STEP_M:g} m. The 2 m map reads heights and crowns
coarsely (against the USGS 3DEP laser clouds of seven hill parks and Alamo Square it
finds {city.get('measured_against_laser', 'a part of the laser crowns; not measured here')}); every tree here is an estimate, not a surveyed stem.

Species mixes (which shape a tree is drawn as; drawn per tree by the engine):
{cited}

Read for them:
{sources}

Format: eo-hills trees EOHT version 1, gzipped (record: f32 x east, f32 z south,
f32 height m, f32 crown radius m, f32 ground (0: the engine takes its own), u16 area,
u16 flags), with each area's rings and species mix in the header.

{len(records)} trees in {len(kept)} greens.
{chr(10).join(counts)}

Output {out.name}, {out.stat().st_size} bytes.
Output SHA-256 {digest(out)}
""")
    return {"trees": len(records), "greens": len(kept), "bytes": out.stat().st_size, "street": street_left, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", type=Path, default=ROOT / "native/tools/data/park-trees-sf.json")
    parser.add_argument("--root", type=Path, default=ROOT, help="what the city file's paths are relative to")
    parser.add_argument("--heights", type=Path, help="the height map (instead of the city file's path)")
    parser.add_argument("--out", type=Path, default=ROOT / "public/data/sf/sf-park-trees.bin.gz")
    args = parser.parse_args()
    city = json.loads(args.city.read_text())
    result = build(city, args.root.resolve(), args.out.resolve(), args.heights)
    print(f"{result['trees']} trees in {result['greens']} greens, {result['bytes']} bytes, {result['street']} left to street trees")
    print("\n".join(result["counts"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract crown candidates for Golden Gate Park. Run with Python 3.12, numpy 2.2.6,
rasterio 1.4.3, scipy 1.15.3 scikit-image 0.25.2 and osmium 4.3.2. The two downloads stay outside Git.
"""

import argparse
import gzip
import json
import struct
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from canopy_common import digest, polygon, read_gzip

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public/data/sf"
HEIGHT_URL = "https://zenodo.org/api/records/15443630/files/CHM_SF_2m.tif/content"
CANOPY_URL = "https://data.sfgov.org/resource/ni2e-vpbg.geojson?" + urlencode(
    {
        "$where": "intersects(the_geom, 'POLYGON ((-122.516 37.764,-122.451 37.764,-122.451 37.775,-122.516 37.775,-122.516 37.764))')",
        "$limit": "50000",
        "$order": ":id",
    }
)
INPUTS = [
    (
        "CHM_SF_2m.tif",
        "dcd75c27ee82c829ef162f502c3970867ecf04de7f95f1fe93901991d648c509",
        HEIGHT_URL,
    ),
    (
        "urban-tree-canopy.geojson",
        "03967062e32f74afa43b2030317c6256b16d8a45bbcfcfa9f970da064c24d003",
        CANOPY_URL,
    ),
]


def main():
    import osmium

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument(
        "osm_extract",
        type=Path,
        help="BBBike San Francisco PBF locked by sf-city.NOTICE.txt",
    )
    args = parser.parse_args()
    pbf_hash = digest(args.osm_extract)
    if pbf_hash != "cfccab232942ae8bfea5933704361ea6011817b913a00f5c74294896791b22cd":
        raise ValueError("unrecognised OSM tree snapshot")
    for name, checksum, url in INPUTS:
        if digest(args.source_dir / name) != checksum:
            raise ValueError(f"unrecognised {name}, expected source {url}")
    parks_file = DATA / "sf-lots-parks.json.gz"
    elevation_file = DATA / "sf-elevation.bin.gz"
    city_file = DATA / "sf-city.json.gz"
    trees_file = ROOT / "native/eo-props/data/props-js.json.gz"
    parks = read_gzip(parks_file)
    boundary = next(g for g in parks["greens"] if g["id"] == "w158602261")
    x, z = np.array(boundary["polygon"]).reshape(-1, 2).T
    x0, z0 = np.floor([min(x) / 2, min(z) / 2]).astype(int) * 2
    shape = (int(np.ceil((max(z) - z0) / 2)), int(np.ceil((max(x) - x0) / 2)))
    metre_grid = Affine(2, 0, x0, 0, 2, z0)
    with gzip.open(elevation_file, "rb") as stream:
        assert stream.read(4) == b"EOEL"
        meta = json.loads(stream.read(struct.unpack("<I", stream.read(4))[0]))
    mx = meta["projection"]["metersPerDegreeLon"]
    mz = meta["projection"]["metersPerDegreeLat"]
    grid = (
        Affine(1 / mx, 0, meta["center"]["lon"], 0, -1 / mz, meta["center"]["lat"])
        * metre_grid
    )
    heights = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(args.source_dir / INPUTS[0][0]) as ds:
        reproject(
            rasterio.band(ds, 1),
            heights,
            dst_transform=grid,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )

    def mask(shapes, transform=metre_grid):
        return rasterize(
            shapes, out_shape=shape, transform=transform, dtype="uint8"
        ).astype(bool)

    inside = mask([polygon(boundary["polygon"], boundary["holes"])])
    if not np.all(np.isfinite(heights[inside])):
        raise ValueError("LiDAR heights do not cover the park")
    features = json.loads((args.source_dir / INPUTS[1][0]).read_bytes())["features"]
    canopy = mask((f["geometry"] for f in features), grid)
    city = read_gzip(city_file)
    obstacles = [(a["polygon"], a.get("holes", [])) for a in parks["water"]]
    obstacles += [
        (b["points"], [])
        for group in ["detailBuildings", "coarseBuildings"]
        for b in city[group]
        if len(b.get("points", [])) >= 6
    ]
    x1, z1 = max(x), max(z)
    obstacles = [
        polygon(p, h)
        for p, h in obstacles
        if min(p[::2]) <= x1
        and max(p[::2]) >= x0
        and min(p[1::2]) <= z1
        and max(p[1::2]) >= z0
    ]
    # A DSM includes roofs and the ground. A canopy polygon alone can be historic.
    # Require tree cover AND a raised return outside known roofs and open water.
    eligible = inside & canopy & ~mask(obstacles) & (heights >= 3.0)
    smooth = ndimage.gaussian_filter(np.where(eligible, heights, 0), sigma=0.65)
    peaks = peak_local_max(
        smooth,
        labels=eligible.astype("uint8"),
        min_distance=2,
        threshold_abs=3.5,
        exclude_border=False,
        p_norm=2,
    )
    markers = np.zeros(shape, dtype="int32")
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-smooth, markers, mask=eligible, compactness=0.35)
    slices = ndimage.find_objects(labels)
    inventory = read_gzip(trees_file)["trees"]
    street = np.asarray(inventory["data"]).reshape(-1, inventory["stride"])
    street_tree = cKDTree(street[:, :2] / 10)
    crowns = []
    for index, (row, col) in enumerate(peaks):
        region = slices[index]
        cells = labels[region] == index + 1
        if cells.sum() < 4:
            continue
        # Area-equivalent radius, and the high canopy percentile rather than a stray return.
        radius = np.sqrt(4 * cells.sum() / np.pi)
        height = np.percentile(heights[region][cells], 95)
        cx, cz = int(x0 + 2 * col + 1), int(z0 + 2 * row + 1)
        if street_tree.query((cx, cz))[0] <= radius:
            continue
        # Preserve patch area in an ellipse aligned to the occupied cell centres.
        # A square cell also has a within-cell variance of 1/12 pixel squared.
        rows, cols = np.nonzero(cells)
        covariance = np.cov([cols, rows], bias=True) + np.eye(2) / 12
        values, axes = np.linalg.eigh(covariance)
        stretch = (values[1] / values[0]) ** 0.25
        major, minor = radius * stretch, radius / stretch
        angle = np.arctan2(axes[1, 1], axes[0, 1]) % np.pi
        crowns.append(
            (
                cx,
                cz,
                round(float(height) * 10),
                round(major * 10),
                round(minor * 10),
                round(np.degrees(angle) * 10) % 1800,
            )
        )
    # Prefer mapped palm stems where a raised crown can also be identified.
    # The Recreation and Park Department identifies the palms along the
    # Conservatory stairs. The OSM stems here have no individual species tag.
    stair_palms = {10725865300, 10725865301, 10725865302, 10725865303}
    centers = cKDTree([(c[0], c[1]) for c in crowns])
    matched = {}
    for node in osmium.FileProcessor(args.osm_extract, osmium.osm.NODE):
        if node.tags.get("natural") != "tree":
            continue
        tagged = (
            node.tags.get("leaf_type") == "palm"
            or node.tags.get("species") == "Jubaea chilensis"
        )
        if not tagged and node.id not in stair_palms:
            continue
        px = (node.location.lon - meta["center"]["lon"]) * mx
        pz = (meta["center"]["lat"] - node.location.lat) * mz
        ci, ri = int(np.floor((px - x0) / 2)), int(np.floor((pz - z0) / 2))
        if not (0 <= ri < shape[0] and 0 <= ci < shape[1] and inside[ri, ci]):
            continue
        distance, idx = centers.query((px, pz))
        if (
            distance <= min(8.0, crowns[idx][3] / 10)
            and street_tree.query((px, pz))[0] > 2.0
        ):
            matched.setdefault(idx, []).append(
                (round(px), round(pz), 1 if tagged else 2)
            )
    records = []
    for idx, crown in enumerate(crowns):
        if idx not in matched:
            records.append((*crown, 0))
            continue
        # A single segment may contain two explicitly mapped trunks.
        palms = sorted(set(matched[idx]))
        for px, pz, source in palms:
            divisor = np.sqrt(len(palms))
            records.append(
                (
                    px,
                    pz,
                    crown[2],
                    round(crown[3] / divisor),
                    round(crown[4] / divisor),
                    crown[5],
                    source,
                )
            )
    crowns = sorted(records)
    out = DATA / "golden-gate-park-canopy.bin.gz"
    payload = struct.pack("<4sI", b"EOC2", len(crowns))
    payload += b"".join(struct.pack("<hhHHHHB", *c) for c in crowns)
    out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    inputs = "\n".join(f"{url}\n{name} SHA-256 {sha}" for name, sha, url in INPUTS)
    local = "\n".join(
        f"{f.relative_to(ROOT)} SHA-256 {digest(f)}"
        for f in [parks_file, elevation_file, city_file, trees_file]
    )
    out.with_name(
        "golden-gate-park-canopy.NOTICE.txt"
    ).write_text(f"""Golden Gate Park crown estimates

Kyle Kristian Kabasares (2025), A 2-Meter Resolution Height Above Ground Map of San
Francisco from USGS 3DEP Airborne LiDAR Data, v1, DOI 10.5281/zenodo.15443630.
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Original returns from USGS.
City and County of San Francisco, Planning Department, Urban Tree Canopy (ni2e-vpbg),
2013 Urban Forest Plan analysis, data revised 2016-07-12, Open Data Commons PDDL 1.0,
https://opendatacommons.org/licenses/pddl/1-0/. Both inputs retrieved 2026-11-22.
{inputs}

Modified by filtering to mapped canopy within the park, masking roofs/open water,
segmenting raised returns into crowns and excluding existing street tree sites.
The local footprint and lake geometry includes © OpenStreetMap contributors,
ODbL 1.0, https://www.openstreetmap.org/copyright. This derived database is distributed
under ODbL 1.0 with the height dataset attribution above. See companion input notices.
{local}

Builder: native/tools/build-park-canopy.py. EOC2, u32 count, then sorted records
(i16 east m, i16 south m, u16 height dm, u16 major radius dm, u16 minor radius dm, u16 major-axis heading from east toward south in tenths of a degree, u8 form source: 0 inferred, 1 OSM palm, 2 park stair palm), little endian.
Crown maxima are inferred tree locations. Most species and stems remain inferred. Mapped palm stems use the BBBike extract
locked by sf-city.NOTICE.txt, https://download.bbbike.org/osm/bbbike/SanFrancisco/
OSM extract SHA-256 {pbf_hash}. The documented palms flanking the Conservatory stairs:
https://sfrecpark.org/Facilities/Facility/Details/Conservatory-of-Flowers-226
{sum(c[-1] == 1 for c in crowns)} OSM-tagged palms and {sum(c[-1] == 2 for c in crowns)} park stair palms matched to crown segments.
{len(crowns)} crown candidates. Output SHA-256 {digest(out)}
""")
    print(
        f"{len(crowns)} crowns; height/major/minor radii, metres (5th, 50th, 95th percentiles):"
    )
    print(np.percentile(np.array(crowns)[:, 2:5] / 10, [5, 50, 95], axis=0))


if __name__ == "__main__":
    main()

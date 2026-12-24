#!/usr/bin/env python3
"""Rasterise the world's ecoregions and climate classes into one small grid.

The vegetation's place lookup (`eo-props` `veg_region::climate`) reads it: any
latitude and longitude gives an ecoregion (hence its realm and biome) and a
Koeppen-Geiger class. Standard library and Pillow only.

  Ecoregions 2017 (CC BY 4.0), https://ecoregions.appspot.com/
    https://storage.googleapis.com/teow2016/Ecoregions2017.zip
  Beck et al. 2023 Koeppen-Geiger maps, 1991-2020 (CC BY 4.0),
    https://www.gloh2o.org/koppen/
    https://ndownloader.figshare.com/files/61012822  (koppen_geiger_tif.zip)

  python3 scripts/vegetation/build-biome-grid.py \
      --ecoregions Ecoregions2017.zip --koppen koppen_geiger_tif.zip \
      --out native/eo-props/data/biome-grid-v1.bin.gz

Land is drawn at 0.05 degrees and each 0.25 degree cell takes the commonest
ecoregion and class of its land. A cell with no land takes the nearest land's
and is marked as sea. The output is the same bytes for the same inputs.
"""

import argparse
import array
import collections
import gzip
import hashlib
import heapq
import io
import json
import math
import struct
import sys
import zipfile

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 1440, 720  # 0.25 degrees
FINE = 5  # fine pixels per cell side: 0.05 degrees
SEA = 0x8000
REALMS = {
    "Australasia": "AA", "Antarctica": "AN", "Afrotropic": "AT", "Indomalayan": "IM",
    "Nearctic": "NA", "Neotropic": "NT", "Oceania": "OC", "Palearctic": "PA", "N/A": "none",
}
# Ecoregions 2017 BIOME_NUM 1..14; its one "N/A" record is rock and ice, 15 here.
BIOMES = [
    "tropical and subtropical moist broadleaf forest",
    "tropical and subtropical dry broadleaf forest",
    "tropical and subtropical coniferous forest",
    "temperate broadleaf and mixed forest",
    "temperate conifer forest",
    "boreal forest",
    "tropical and subtropical grassland, savanna and shrubland",
    "temperate grassland, savanna and shrubland",
    "flooded grassland and savanna",
    "montane grassland and shrubland",
    "tundra",
    "mediterranean forest, woodland and scrub",
    "desert and xeric shrubland",
    "mangrove",
    "rock and ice",
]
KOPPEN = (
    "Af Am Aw BWh BWk BSh BSk Csa Csb Csc Cwa Cwb Cwc Cfa Cfb Cfc Dsa Dsb Dsc Dsd "
    "Dwa Dwb Dwc Dwd Dfa Dfb Dfc Dfd ET EF"
).split()  # the archive's legend.txt, values 1..30


def member(path, suffix):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        return z.read(name)


def records(dbf):
    n, header, size = struct.unpack("<IHH", dbf[4:12])
    fields, at = [], 32
    while dbf[at] != 13:
        fields.append((dbf[at:at + 11].split(b"\0")[0].decode(), dbf[at + 16]))
        at += 32
    for i in range(n):
        p, row = header + i * size + 1, {}
        for name, length in fields:
            value = dbf[p:p + length]
            try:  # the file mixes the two
                row[name] = value.decode("utf-8").strip()
            except UnicodeDecodeError:
                row[name] = value.decode("latin-1").strip()
            p += length
        yield row


def outer_rings(shp):
    """(area in square degrees, record index, x, y) of every outer ring."""
    at, index = 100, 0
    while at < len(shp):
        length = struct.unpack(">i", shp[at + 4:at + 8])[0] * 2
        body = at + 8
        at = body + length
        kind = struct.unpack("<i", shp[body:body + 4])[0]
        if kind != 0:
            assert kind == 5, f"not a polygon: {kind}"
            parts, points = struct.unpack("<ii", shp[body + 36:body + 44])
            starts = list(struct.unpack(f"<{parts}i", shp[body + 44:body + 44 + 4 * parts]))
            xy = array.array("d")
            first = body + 44 + 4 * parts
            xy.frombytes(shp[first:first + 16 * points])
            if sys.byteorder == "big":
                xy.byteswap()
            for a, b in zip(starts, starts[1:] + [points]):
                x, y = xy[2 * a:2 * b:2], xy[2 * a + 1:2 * b:2]
                twice = sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(len(x) - 1))
                if twice < 0:  # clockwise: an outer ring
                    yield -twice / 2, index, x, y
        index += 1


def land_ecoregions(path):
    """The ecoregion table and a fine raster of 1 + table index (0: no land)."""
    table = []
    for row in records(member(path, ".dbf")):
        realm = REALMS[row["REALM"]]
        biome = 15 if realm == "none" else int(float(row["BIOME_NUM"]))
        table.append([row["ECO_NAME"], realm, biome])
    image = Image.new("I", (WIDTH * FINE, HEIGHT * FINE), 0)
    draw = ImageDraw.Draw(image)
    scale = WIDTH * FINE / 360.0
    # Largest first, so an ecoregion inside another's hole is drawn over it.
    rings = sorted(outer_rings(member(path, ".shp")), key=lambda r: (-r[0], r[1]))
    for _, index, x, y in rings:
        if len(x) < 3:
            continue
        xy = [((a + 180.0) * scale - 0.5, (90.0 - b) * scale - 0.5) for a, b in zip(x, y)]
        draw.polygon(xy, fill=index + 1)
    return table, image


def commonest(values):
    values = [v for v in values if v]
    if not values:
        return 0
    if values.count(values[0]) == len(values):
        return values[0]
    count = collections.Counter(values)
    return min(count, key=lambda v: (-count[v], v))


def cells_of_fine(image):
    out = []
    for row in range(HEIGHT):
        strip = list(image.crop((0, row * FINE, WIDTH * FINE, (row + 1) * FINE)).getdata())
        rows = [strip[j * WIDTH * FINE:(j + 1) * WIDTH * FINE] for j in range(FINE)]
        for col in range(WIDTH):
            block = []
            for r in rows:
                block += r[col * FINE:(col + 1) * FINE]
            out.append(commonest(block))
    return out


def cells_of_koppen(path):
    image = Image.open(io.BytesIO(member(path, "1991_2020/koppen_geiger_0p1.tif")))
    assert image.size == (3600, 1800)
    px = image.load()
    cols = [[] for _ in range(WIDTH)]
    rows = [[] for _ in range(HEIGHT)]
    for i in range(3600):
        cols[int((i + 0.5) * WIDTH / 3600)].append(i)
    for j in range(1800):
        rows[int((j + 0.5) * HEIGHT / 1800)].append(j)
    return [commonest([px[i, j] for j in rows[r] for i in cols[c]]) for r in range(HEIGHT) for c in range(WIDTH)]


def nearest_land(cells):
    """Fill every empty (0) cell from the nearest filled one, by great circle."""
    lat = [math.radians(90.0 - (r + 0.5) * 180.0 / HEIGHT) for r in range(HEIGHT)]
    lon = [math.radians(-180.0 + (c + 0.5) * 360.0 / WIDTH) for c in range(WIDTH)]
    sin_cos = [(math.sin(a), math.cos(a)) for a in lat]

    def neighbours(i):
        r, c = divmod(i, WIDTH)
        for dr in (-1, 0, 1):
            if 0 <= r + dr < HEIGHT:
                for dc in (-1, 0, 1):
                    yield (r + dr) * WIDTH + (c + dc) % WIDTH

    def far(a, b):
        (ra, ca), (rb, cb) = divmod(a, WIDTH), divmod(b, WIDTH)
        cosine = sin_cos[ra][0] * sin_cos[rb][0] + sin_cos[ra][1] * sin_cos[rb][1] * math.cos(lon[ca] - lon[cb])
        return -cosine  # grows with the distance

    out = list(cells)
    heap = []
    for i, v in enumerate(cells):
        if v:
            for j in neighbours(i):
                if not cells[j]:
                    heap.append((far(i, j), j, i))
    heapq.heapify(heap)
    while heap:
        _, i, source = heapq.heappop(heap)
        if out[i]:
            continue
        out[i] = cells[source]
        for j in neighbours(i):
            if not out[j]:
                heapq.heappush(heap, (far(source, j), j, source))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ecoregions", required=True)
    ap.add_argument("--koppen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    table, image = land_ecoregions(args.ecoregions)
    eco = cells_of_fine(image)
    land = [v != 0 for v in eco]
    eco = nearest_land(eco)
    koppen = nearest_land(cells_of_koppen(args.koppen))

    plane = array.array("H", (eco[i] - 1 | (0 if land[i] else SEA) for i in range(WIDTH * HEIGHT)))
    if sys.byteorder == "big":
        plane.byteswap()
    header = json.dumps(
        {"width": WIDTH, "height": HEIGHT, "biomes": BIOMES, "koppen": KOPPEN, "ecoregions": table},
        separators=(",", ":"), ensure_ascii=False,
    ).encode()
    raw = b"EOBIOME1" + struct.pack("<I", len(header)) + header + plane.tobytes() + bytes(koppen)
    packed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed, compresslevel=9, mtime=0) as z:
        z.write(raw)
    with open(args.out, "wb") as f:
        f.write(packed.getvalue())
    for path in (args.ecoregions, args.koppen, args.out):
        with open(path, "rb") as f:
            print(hashlib.sha256(f.read()).hexdigest(), path)
    print(f"{len(table)} ecoregions, {sum(land)} land cells, {len(packed.getvalue())} bytes")


if __name__ == "__main__":
    main()

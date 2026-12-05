"""Measure how San Francisco's surface car parks are actually laid out, from the
stalls OpenStreetMap maps one by one (sf-parking-osm.json.gz `stalls`), inside
the car-park outlines (sf-lots-parks.json.gz `lots`).

No standard sets the drive aisle of a San Francisco lot (Planning Code Sec. 155(h);
standards entry `parking-lot-aisle-width-sf` is unverified), so the game's lot
layouts take their aisles, stall depths and spacing from this survey.

For every mapped single stall with four corners: its row line (the short side
that lies along the row), its angle to that line (90, 60 or 45 degrees, a
parallelogram for angled stalls), its depth perpendicular to the row line
(area / width) and its spacing along the row (the short side). The aisle in
front of a stall is the gap, perpendicular to its row line, to the nearest
stall of a parallel row within 6 m along the row whose centre is more than 2 m
past both half depths (a facing row across the aisle), kept when under 12 m.

Writes public/data/sf/sf-lot-survey.json.gz and its NOTICE:
  * `city`: per stall angle the count and the quartiles of aisle, depth and spacing (metres);
  * `lots`: per car park holding mapped stalls, its OSM id, stall count, dominant angle,
    row direction (unit vector, x east z south) and the medians of the same measures.

  python3 scripts/world-data/build-sf-lot-survey.py
"""
import collections
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

VERSION = "sf-lot-survey-v1"
root = Path(__file__).resolve().parents[2]
sf = root / "public/data/sf"
SRC = {"stalls": sf / "sf-parking-osm.json.gz", "lots": sf / "sf-lots-parks.json.gz"}
ROW_PARALLEL_COS = 0.94   # rows within about 20 degrees count as parallel
FACING_ALONG_M = 6.0      # a facing stall lies within this distance along the row
FACING_PAST_M = 2.0       # ... and more than this beyond both half depths
AISLE_MAX_M = 12.0        # wider gaps are open lot, not one aisle
GRID_M = 20.0


def pairs(flat):
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]


def angle_class(deg):
    return 90 if deg > 80 else 60 if deg > 52 else 45 if deg > 38 else 0


def inside(x, z, ring):
    c, j = False, len(ring) - 1
    for i in range(len(ring)):
        (xi, zi), (xj, zj) = ring[i], ring[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            c = not c
        j = i
    return c


def quart(v):
    return [round(x, 3) for x in statistics.quantiles(v, n=4)] if len(v) >= 4 else None


raw = {k: p.read_bytes() for k, p in SRC.items()}
osm = json.loads(gzip.decompress(raw["stalls"]))
lots = [l for l in json.loads(gzip.decompress(raw["lots"]))["lots"] if not l["building"]]

stalls = []
for kind, cap, access, geom in osm["stalls"]:
    p = pairs(geom)
    if len(p) >= 5 and p[0] == p[-1]:
        p = p[:-1]
    if len(p) != 4 or cap != 1:
        continue
    sides = [(p[(i + 1) % 4][0] - p[i][0], p[(i + 1) % 4][1] - p[i][1]) for i in range(4)]
    lens = [math.hypot(*s) for s in sides]
    lv, wv = (sides[0], sides[1]) if lens[0] + lens[2] >= lens[1] + lens[3] else (sides[1], sides[0])
    length, width = math.hypot(*lv), math.hypot(*wv)
    if width < 1.5 or length < 3.0:
        continue
    deg = math.degrees(math.acos(min(1.0, abs(lv[0] * wv[0] + lv[1] * wv[1]) / (length * width))))
    area = abs(sum(p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1] for i in range(4))) / 2
    r = (wv[0] / width, wv[1] / width)
    stalls.append({"c": (sum(x for x, _ in p) / 4, sum(z for _, z in p) / 4), "r": r, "n": (-r[1], r[0]),
                   "spacing": width, "depth": area / width, "angle": angle_class(deg), "kind": kind})

grid = collections.defaultdict(list)
for i, s in enumerate(stalls):
    grid[(int(s["c"][0] // GRID_M), int(s["c"][1] // GRID_M))].append(i)
for i, s in enumerate(stalls):
    (cx, cz), (nx, nz), (rx, rz) = s["c"], s["n"], s["r"]
    gaps = []
    for gx in range(int(cx // GRID_M) - 1, int(cx // GRID_M) + 2):
        for gz in range(int(cz // GRID_M) - 1, int(cz // GRID_M) + 2):
            for j in grid[(gx, gz)]:
                t = stalls[j]
                if j == i or abs(rx * t["r"][0] + rz * t["r"][1]) < ROW_PARALLEL_COS:
                    continue
                dx, dz = t["c"][0] - cx, t["c"][1] - cz
                if abs(dx * rx + dz * rz) < FACING_ALONG_M:
                    gaps.append(abs(dx * nx + dz * nz) - (s["depth"] + t["depth"]) / 2)
    far = [g for g in gaps if g > FACING_PAST_M]
    s["aisle"] = min(far) if far and min(far) < AISLE_MAX_M else None

city = {}
for a in (90, 60, 45):
    group = [s for s in stalls if s["angle"] == a]
    city[str(a)] = {"stalls": len(group), "aisles": sum(1 for s in group if s["aisle"] is not None),
                    "aisle": quart([s["aisle"] for s in group if s["aisle"] is not None]),
                    "depth": quart([s["depth"] for s in group]), "spacing": quart([s["spacing"] for s in group])}

lot_rows = []
for l in lots:
    ring = pairs(l["polygon"])
    xs, zs = [x for x, _ in ring], [z for _, z in ring]
    near = set()
    for gx in range(int(min(xs) // GRID_M), int(max(xs) // GRID_M) + 1):
        for gz in range(int(min(zs) // GRID_M), int(max(zs) // GRID_M) + 1):
            near.update(grid.get((gx, gz), []))
    held = [stalls[i] for i in near if inside(*stalls[i]["c"], ring)]
    if not held:
        continue
    angle = collections.Counter(s["angle"] for s in held).most_common(1)[0][0]
    # row direction: the doubled-angle mean, so opposite directions agree
    sx = sum(math.cos(2 * math.atan2(s["r"][1], s["r"][0])) for s in held)
    sz = sum(math.sin(2 * math.atan2(s["r"][1], s["r"][0])) for s in held)
    th = math.atan2(sz, sx) / 2
    med = lambda k: round(statistics.median(v), 3) if (v := [s[k] for s in held if s[k] is not None]) else None
    lot_rows.append({"osm": l["osm"], "stalls": len(held), "angle": angle, "row": [round(math.cos(th), 5), round(math.sin(th), 5)],
                     "aisle": med("aisle"), "depth": med("depth"), "spacing": med("spacing")})

doc = {"version": VERSION, "city": city, "lots": lot_rows,
       "fields": {"city": "per stall angle (degrees): stalls measured, stalls with a facing row, quartiles [25, 50, 75] of aisle, depth and spacing in metres",
                  "lots": "per car park with mapped stalls: OSM id, stalls inside, dominant angle, row direction [x, z] (x east, z south), medians in metres"}}
bio = io.BytesIO()
with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
    gz.write(json.dumps(doc, separators=(",", ":")).encode())
target = sf / "sf-lot-survey.json.gz"
target.write_bytes(bio.getvalue())
digest = lambda b: hashlib.sha256(b).hexdigest()
rows = "".join(f"  {a} degrees: {c['stalls']} stalls ({c['aisles']} facing a row across an aisle); aisle {c['aisle']}, depth {c['depth']}, spacing {c['spacing']} (m, quartiles)\n"
               for a, c in city.items())
(sf / "sf-lot-survey.NOTICE.txt").write_text(
    "sf-lot-survey.json.gz - How San Francisco's surface car parks are laid out, measured from the stalls\n"
    "OpenStreetMap maps one by one\n\n"
    "Contains information from OpenStreetMap, which is made available here under the\n"
    "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
    "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n\n"
    "Inputs (both Derivative Databases of OpenStreetMap in this folder):\n"
    f"  sf-parking-osm.json.gz  sha256 {digest(raw['stalls'])}\n"
    f"  sf-lots-parks.json.gz   sha256 {digest(raw['lots'])}\n"
    f"Produced by:   scripts/world-data/build-sf-lot-survey.py ({VERSION})\n"
    f"Output sha256: {digest(target.read_bytes())} (sf-lot-survey.json.gz)\n\n"
    f"Measured: {len(stalls)} single four-corner stalls; {len(lot_rows)} car parks hold mapped stalls.\n" + rows +
    "Method: see the builder's docstring. Mapped stalls are traced from imagery by volunteers, so a single\n"
    "stall can be off by tens of centimetres; the quartiles, not single stalls, are what the game reads.\n"
    "No names are carried. Any public use must keep this attribution and share derivative databases under the ODbL.\n"
)
print(json.dumps(city, indent=1))
print(len(lot_rows), "lots;", target.stat().st_size, "bytes")

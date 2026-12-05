"""Find San Francisco's parking garages among the game's buildings, with
their entrances and, where the city publishes it, their capacity.

A building of the game (sf-city.json.gz `detailBuildings`/`coarseBuildings`,
OSM; sf-footprints.json.gz, DataSF) is a garage when
  * OSM tags it a car park (`building=parking` or `amenity=parking`), or
  * an OSM car park mapped as a building or as a multi-storey, underground or
    rooftop car park (sf-lots-parks.json.gz `lots`) covers its centroid or
    shares at least half of the smaller one's area with it.
Its kind: `multi-storey` (decks above ground), `underground` (decks under
another building or a park: only its entrances show) or `rooftop` (a deck on
another building's roof), from the car park's `parking` tag, else
multi-storey for a building tagged `building=parking`, else unknown.
Its entrances: OSM `amenity=parking_entrance` nodes (sf-parking-osm.json.gz
`entrances`) within `ENTRANCE_REACH_M` of its outline. Its capacity: the
SFMTA Managed Off-street Parking garage (sf-parking.json.gz
`facilities` of kind garage) whose point or main entrance lies inside it or within
`FACILITY_REACH_M` of it.

Writes public/data/sf/sf-garages.json.gz and its NOTICE.

  python3 scripts/world-data/build-sf-garages.py
"""
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

VERSION = "sf-garages-v1"
root = Path(__file__).resolve().parents[2]
sf = root / "public/data/sf"
SRC = {k: sf / f for k, f in {"city": "sf-city.json.gz", "footprints": "sf-footprints.json.gz", "lots": "sf-lots-parks.json.gz",
                              "osm": "sf-parking-osm.json.gz", "parking": "sf-parking.json.gz"}.items()}
ENTRANCE_REACH_M = 15.0   # a mapped entrance node sits on or just outside the garage's wall
FACILITY_REACH_M = 30.0   # the SFMTA point is the garage's address point, sometimes across its frontage
GRID_M = 64.0


def pairs(flat):
    p = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)]
    return p[:-1] if len(p) > 1 and p[0] == p[-1] else p


def area(r):
    return abs(sum(r[i][0] * r[(i + 1) % len(r)][1] - r[(i + 1) % len(r)][0] * r[i][1] for i in range(len(r)))) / 2


def inside(p, r):
    c, j = False, len(r) - 1
    for i in range(len(r)):
        (xi, zi), (xj, zj) = r[i], r[j]
        if (zi > p[1]) != (zj > p[1]) and p[0] < (xj - xi) * (p[1] - zi) / (zj - zi) + xi:
            c = not c
        j = i
    return c


def seg_dist(p, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dz * dz
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2))
    return math.hypot(p[0] - a[0] - dx * t, p[1] - a[1] - dz * t)


def dist(p, r):
    return 0.0 if inside(p, r) else min(seg_dist(p, r[i], r[(i + 1) % len(r)]) for i in range(len(r)))


def overlap_share(a, b, step=2.0):
    """Area of a inside b, sampled on a grid, over the smaller area."""
    xs, zs = [p[0] for p in a], [p[1] for p in a]
    n = hit = 0
    x = min(xs) + step / 2
    while x < max(xs):
        z = min(zs) + step / 2
        while z < max(zs):
            if inside((x, z), a):
                n += 1
                hit += inside((x, z), b)
            z += step
        x += step
    return (hit * step * step) / max(1e-9, min(area(a), area(b))) if n else 0.0


raw = {k: p.read_bytes() for k, p in SRC.items()}
load = lambda k: json.loads(gzip.decompress(raw[k]))
city, fp, lots, osm, parking = load("city"), load("footprints"), load("lots"), load("osm"), load("parking")
C = city["meta"]["center"]
P = city["meta"]["projection"]
local = lambda lon, lat: ((lon - C["lon"]) * P["metersPerDegreeLon"], (C["lat"] - lat) * P["metersPerDegreeLat"])

buildings = []  # (id, ring, record)
for key in ("detailBuildings", "coarseBuildings"):
    for b in city[key]:
        if b.get("points"):
            buildings.append((str(b["id"]), pairs(b["points"]), b))
for b in fp["detailBuildings"]:
    buildings.append((str(b["id"]), pairs(b["points"]), b))
grid = {}
for i, (_, r, _) in enumerate(buildings):
    if len(r) < 3:
        continue
    xs, zs = [p[0] for p in r], [p[1] for p in r]
    for gx in range(int(min(xs) // GRID_M), int(max(xs) // GRID_M) + 1):
        for gz in range(int(min(zs) // GRID_M), int(max(zs) // GRID_M) + 1):
            grid.setdefault((gx, gz), []).append(i)


def near(r):
    xs, zs = [p[0] for p in r], [p[1] for p in r]
    out = set()
    for gx in range(int(min(xs) // GRID_M), int(max(xs) // GRID_M) + 1):
        for gz in range(int(min(zs) // GRID_M), int(max(zs) // GRID_M) + 1):
            out.update(grid.get((gx, gz), []))
    return out


garages = {}  # building index -> record
for i, (bid, r, b) in enumerate(buildings):
    if b.get("building") == "parking" or b.get("amenity") == "parking":
        garages[i] = {"kind": "multi-storey" if b.get("building") == "parking" else "", "how": "osm-tag"}
park_lots = [l for l in lots["lots"] if l["building"] or l["parking"] in ("multi-storey", "underground", "rooftop")]
for l in park_lots:
    lr = pairs(l["polygon"])
    if len(lr) < 3:
        continue
    lc = (sum(p[0] for p in lr) / len(lr), sum(p[1] for p in lr) / len(lr))
    for i in near(lr):
        bid, r, b = buildings[i]
        if len(r) < 3:
            continue
        bc = (sum(p[0] for p in r) / len(r), sum(p[1] for p in r) / len(r))
        if inside(bc, lr) or inside(lc, r) or overlap_share(r, lr) >= 0.5:
            g = garages.setdefault(i, {"kind": "", "how": "osm-car-park"})
            g["kind"] = l["parking"] if l["parking"] in ("multi-storey", "underground", "rooftop") else g["kind"]
            g.setdefault("lot", l["osm"])

# only the city's garages: its surface lots are drawn by the lots (`--lot-surface`), not as buildings
facilities = [f for f in parking["facilities"] if f["kind"] == "garage"]
out = []
for i, g in sorted(garages.items()):
    bid, r, b = buildings[i]
    ents = [{"at": [round(e[0], 2), round(e[1], 2)], "kind": e[2], "access": e[3]} for e in osm["entrances"] if dist((e[0], e[1]), r) <= ENTRANCE_REACH_M]
    cap = None
    for f in facilities:
        for p in (f.get("at"), f.get("entrance")):
            if p and dist(tuple(p), r) <= FACILITY_REACH_M and (cap is None or f["capacity"] > cap["capacity"]):
                cap = {"name": f["name"], "capacity": f["capacity"], "kind": f["kind"], "owner": f["owner"]}
    out.append({"building": bid, "kind": g["kind"] or "unknown", "found_by": g["how"], "lot": g.get("lot"), "levels": b.get("levels"), "height": b.get("height") or None,
                "area": round(area(r), 1), "entrances": ents, "city_facility": cap})

# Floor-to-floor, surveyed: height / levels of the garages that record both (two levels or more),
# leaving out a height of exactly 3.2 m a level (the extract's default for a record with levels only).
import statistics
ftf = sorted(round(g["height"] / g["levels"], 3) for g in out if g["levels"] and g["height"] and g["levels"] >= 2 and abs(g["height"] / g["levels"] - 3.2) > 1e-6)
survey = {"floorToFloor": {"garages": len(ftf), "quartiles": [round(q, 3) for q in statistics.quantiles(ftf, n=4)] if len(ftf) >= 4 else None}}
doc = {"version": VERSION, "garages": out, "survey": survey, "fields": {"survey": "floorToFloor: garages measured and the quartiles [25, 50, 75] of height / levels, metres", "garages": "building (the game's building id), kind (multi-storey, underground, rooftop, unknown), found_by, lot (the OSM car park), levels and height as the record has them (null: unknown), area (m2), entrances (OSM nodes within reach: at [x, z], parking kind, access), city_facility (SFMTA garage or lot within reach: name, capacity, kind, owner)"}}
bio = io.BytesIO()
with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
    gz.write(json.dumps(doc, separators=(",", ":")).encode())
target = sf / "sf-garages.json.gz"
target.write_bytes(bio.getvalue())
digest = lambda b: hashlib.sha256(b).hexdigest()
kinds = {}
for g in out:
    kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
(sf / "sf-garages.NOTICE.txt").write_text(
    "sf-garages.json.gz - San Francisco's parking garages among the game's buildings, with their entrances and\n"
    "the city's capacities\n\n"
    "Contains information from OpenStreetMap, which is made available here under the\n"
    "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
    "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n"
    "and from DataSF (City and County of San Francisco), PDDL 1.0: Building Footprints (in sf-footprints.json.gz)\n"
    "and SFMTA Managed Off-street Parking (in sf-parking.json.gz).\n\n"
    "Inputs (in this folder):\n" + "".join(f"  {SRC[k].name:24s} sha256 {digest(raw[k])}\n" for k in SRC) +
    f"Produced by:   scripts/world-data/build-sf-garages.py ({VERSION})\n"
    f"Output sha256: {digest(target.read_bytes())} (sf-garages.json.gz)\n\n"
    f"Kept: {len(out)} garage buildings ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))}); "
    f"{sum(1 for g in out if g['entrances'])} with mapped entrances ({sum(len(g['entrances']) for g in out)} entrances); "
    f"{sum(1 for g in out if g['city_facility'])} matched to an SFMTA garage or lot with its capacity.\n"
    f"Surveyed floor-to-floor: {survey['floorToFloor']} (height / levels, the extract's 3.2 m default left out).\n"
    "Method: see the builder's docstring. Any public use must keep this attribution and share derivative databases under the ODbL.\n"
)
print(len(out), kinds, sum(1 for g in out if g["entrances"]), "with entrances;", sum(1 for g in out if g["city_facility"]), "with capacity;", target.stat().st_size, "bytes")
for g in out:
    if g["city_facility"]:
        print("  ", g["building"], g["kind"], g["levels"], g["height"], g["area"], g["city_facility"]["name"], g["city_facility"]["capacity"], len(g["entrances"]), "entrances")

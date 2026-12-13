#!/usr/bin/env python3
"""Check the vegetation bench paths against the repository's data.

The paths are in native/eo-app/src/bench/veg_bench.rs (`--segments veg`). This script
reads their latitude and longitude constants from that file. It checks every place fact
the file's comments cite and prints the numbers. It reads only tracked files:

- the projection (the `meta` of public/data/sf/sf-city.json.gz) and the roads in the same
  file, which are OSM ways with their ids and tags;
- the OSM greens and water in sf-lots-parks.json.gz;
- the DataSF inventory in sf-tree-sizes.json.gz;
- the Urban Tree Database crown equations in sf-tree-allometry.json;
- the park's crowns in golden-gate-park-canopy.bin.gz.

Nothing under external/ is needed. The eo-app tests in veg_bench.rs check the same
places at run time (`cargo test --release -p eo-app --bins veg_bench`).

Run from anywhere: python3 -I native/tools/check_veg_bench_paths.py
It exits 1 when a check fails.
"""
import collections
import gzip
import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "public/data/sf"
SOURCE = ROOT / "native/eo-app/src/bench/veg_bench.rs"
SAMPLES = 60  # 61 samples a path, as the Rust tests take them
FOOTWAY_REACH_M = 20.0  # veg_bench.rs FOOTWAY_REACH_M

failures = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def read_paths():
    """The paths' routes as veg_bench.rs gives them: {name: (kind, data)}."""
    src = SOURCE.read_text()
    num = r"(-?\d+(?:\.\d+)?)"
    latlon = rf"LatLon\({num}, {num}\)"
    lines = {}
    for name, body in re.findall(r"const (\w+): \[LatLon; \d+\] = \[(.*?)\];", src, re.S):
        lines[name] = [(float(a), float(b)) for a, b in re.findall(latlon, body)]
    table = src[src.index("pub static PATHS"):src.index("/// Whether `--segments`")]
    paths = {}
    for entry in re.findall(r"VegPath \{(.*?)\n    \},", table, re.S):
        name = re.search(r'name: "(\w+)"', entry).group(1)
        if m := re.search(r"Route::Walk \{ line: &(\w+),.*?out_and_back: (true|false)", entry):
            paths[name] = ("walk", {"line": lines[m.group(1)], "out_and_back": m.group(2) == "true"})
        elif m := re.search(rf"Route::(Orbit|Aerial) \{{ centre: {latlon}, radius_m: {num}", entry):
            paths[name] = (m.group(1).lower(), {"centre": (float(m.group(2)), float(m.group(3))), "radius_m": float(m.group(4))})
    return paths


city = json.load(gzip.open(DATA / "sf-city.json.gz"))
meta = city["meta"]
CENTRE, PROJ = meta["center"], meta["projection"]


def plan(lat, lon):
    """Latitude and longitude to the survey's plan (x east, z south, metres; 1:1)."""
    return ((lon - CENTRE["lon"]) * PROJ["metersPerDegreeLon"], -(lat - CENTRE["lat"]) * PROJ["metersPerDegreeLat"])


def pairs(flat):
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]


def along(pts, n):
    """n + 1 points evenly along a polyline (veg_bench.rs `along`), and its length."""
    lens = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(lens)
    out = []
    for i in range(n + 1):
        s = total * i / n
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            if s <= lens[k] or k + 2 == len(pts):
                t = min(s, lens[k]) / lens[k]
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                break
            s -= lens[k]
    return out, total


def inside(pt, ring):
    x, z = pt
    c = False
    for i in range(len(ring)):
        x1, z1 = ring[i]
        x2, z2 = ring[(i + 1) % len(ring)]
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
            c = not c
    return c


def in_area(pt, f):
    return inside(pt, pairs(f["polygon"])) and not any(inside(pt, pairs(h)) for h in f.get("holes") or [])


def frame_along(a, b):
    """The walk a -> b: unit direction, and a point's (along, across) in metres."""
    d = (b[0] - a[0], b[1] - a[1])
    n = math.hypot(*d)
    u = (d[0] / n, d[1] / n)
    return u, lambda p: ((p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1], -(p[0] - a[0]) * u[1] + (p[1] - a[1]) * u[0])


def crossing(a, u, p, q):
    """Where segment p-q crosses the line through a along u, in metres along it."""
    e = (q[0] - p[0], q[1] - p[1])
    den = u[0] * e[1] - u[1] * e[0]
    if abs(den) < 1e-9:
        return None
    w = (p[0] - a[0], p[1] - a[1])
    s = (w[0] * e[1] - w[1] * e[0]) / den
    t = (w[0] * u[1] - w[1] * u[0]) / den
    return s if 0 <= t <= 1 else None


paths = read_paths()
check(sorted(paths) == sorted(["tree_street", "under_crown", "park_trail", "forest_walk", "hill_scrub", "lawn_walk", "canopy_aerial"]), f"veg_bench.rs gives the seven paths ({sorted(paths)})")
areas = json.load(gzip.open(DATA / "sf-lots-parks.json.gz"))
greens = {g["id"]: g for g in areas["greens"]}
trees = json.load(gzip.open(DATA / "sf-tree-sizes.json.gz"))
tree_xz = [(x / 10, z / 10) for x, z in zip(trees["x"], trees["z"])]

# every walk: its length and heading, the greens its samples fall in, no sample in water
samples = {}
for name, (kind, p) in paths.items():
    if kind != "walk":
        continue
    pts = [plan(*q) for q in p["line"]]
    s, total = along(pts, SAMPLES)
    samples[name] = (s, total, pts)
    hits = collections.Counter(g["id"] + ":" + g["kind"] for pt in s for g in greens.values() if in_area(pt, g))
    wet = sum(any(in_area(pt, w) for w in areas["water"]) for pt in s)
    heading = math.degrees(math.atan2(pts[-1][0] - pts[0][0], -(pts[-1][1] - pts[0][1]))) % 360
    print(f"{name}: {total:.1f} m, heading {heading:.0f}, {len(s)} samples; greens {hits.most_common(4)}")
    check(wet == 0, f"{name}: no sample in an OSM water polygon ({wet})")
    want = 86.1 if name == "park_trail" else 150.0
    check(abs(total - want) < 1.0, f"{name}: {total:.1f} m long (want {want})")


def share(name, ids):
    s = samples[name][0]
    return sum(any(in_area(pt, greens[i]) for i in ids) for pt in s), len(s)


# tree_street: Octavia Boulevard; the inventory trees near it; the cross streets
s, total, (a, b) = samples["tree_street"]
u, local = frame_along(a, b)
near = collections.Counter()
for k, t in enumerate(tree_xz):
    along_m = min(max(local(t)[0], 0.0), total)
    if math.dist(t, (a[0] + u[0] * along_m, a[1] + u[1] * along_m)) <= FOOTWAY_REACH_M:
        near[trees["species"][trees["sp"][k]]] += 1
print(f"tree_street: {sum(near.values())} inventory trees within {FOOTWAY_REACH_M:.0f} m: {near.most_common(6)}")
check(sum(near.values()) >= 100, "tree_street: at least 100 inventory trees within 20 m")
cross = collections.defaultdict(list)
for r in city["roads"]:
    if r.get("name") not in ("Page Street", "Rose Street", "Haight Street", "Market Street"):
        continue
    pts = pairs(r["points"])
    for p, q in zip(pts, pts[1:]):
        if (c := crossing(a, u, p, q)) is not None and -60 < c < total + 60:
            cross[r["name"]].append(c)
    if r["name"] == "Rose Street":
        cross["Rose Street, a node within 25 m across"] += [local(p)[0] for p in pts if abs(local(p)[1]) < 25 and 0 <= local(p)[0] <= total]
for k, v in sorted(cross.items(), key=lambda kv: min(kv[1])):
    print(f"tree_street: {k} at {min(v):.1f}..{max(v):.1f} m along the walk (0..{total:.1f})")
check(any(c < 0 for c in cross["Page Street"]), f"tree_street: starts {-max(c for c in cross['Page Street'] if c < 0):.0f} m south of Page Street")
check(cross["Rose Street, a node within 25 m across"] != [], "tree_street: passes Rose Street")
check(any(0 < c < total for c in cross["Haight Street"]), "tree_street: crosses Haight Street")
check(min(cross["Market Street"]) > total, f"tree_street: ends {min(cross['Market Street']) - total:.0f} m short of Market Street")

# under_crown: DataSF tree 13461 and its crown (the UTD NoCalC equation)
kind, p = paths["under_crown"]
c = plan(*p["centre"])
i = trees["treeid"].index(13461)
species = trees["species"][trees["sp"][i]]
dbh_in = trees["dbh"][i] / 10
check(math.dist(tree_xz[i], c) < 0.5, f"under_crown: the orbit's centre is {math.dist(tree_xz[i], c):.2f} m from tree 13461")
check(species.startswith("Platanus") and dbh_in == 50.0, f"under_crown: tree 13461 is {species}, DBH {dbh_in} in")
plot = trees["plots"][trees["plot"][i]]
check(plot.startswith("4x4"), f"under_crown: tree 13461's plot is {plot!r}, its site {trees['sites'][trees['site'][i]]!r}")
allometry = json.load(open(DATA / "sf-tree-allometry.json"))
eq = next(e for e in allometry["equations"] if e["key"] == "NoCalC/Platanus x acerifolia")["crown"]
x = dbh_in * 2.54
crown = min(max(eq["a"] + eq["b"] * x + eq["c"] * x * x, eq["min"]), eq["max"])
check(eq["eq"] == "quad" and crown / 2 > p["radius_m"], f"under_crown: crown {crown:.1f} m across (UTD NoCalC London planetree), the {p['radius_m']} m orbit under it")

# park_trail: OSM way 498095285 as the city's roads hold it
road = next(r for r in city["roads"] if r.get("id") == 498095285)
way = pairs(road["points"])
_, way_len = along(way, 1)
line = samples["park_trail"][2]
print(f"park_trail: way 498095285 {road['name']!r}, highway {road['highway']}, surface {road['surface']}, {len(way)} nodes, {way_len:.1f} m")
check(len(way) == len(line) and all(math.dist(q, w) < 0.5 for q, w in zip(line, way)), "park_trail: the path's nodes are way 498095285's")
check(share("park_trail", ["w158602261"]) == (61, 61), f"park_trail: inside Golden Gate Park w158602261 {share('park_trail', ['w158602261'])}")

check(share("forest_walk", ["r3307684"]) == (61, 61), f"forest_walk: inside the Mount Sutro reserve r3307684 {share('forest_walk', ['r3307684'])}")
check(share("hill_scrub", ["w699313766"]) == (61, 61), f"hill_scrub: inside scrub w699313766 ({greens['w699313766']['area']:.0f} m2) {share('hill_scrub', ['w699313766'])}")
check(share("lawn_walk", ["w158602261"]) == (61, 61), "lawn_walk: inside Golden Gate Park")
k, n = share("lawn_walk", ["w1092676135", "w1092676137"])
check(k / n >= 0.9, f"lawn_walk: {k} of {n} samples on the Polo Field's pitches (w1092676135, w1092676137)")

# canopy_aerial: the ring's middle in the park, and the park's crowns round it
kind, p = paths["canopy_aerial"]
c = plan(*p["centre"])
check(in_area(c, greens["w158602261"]), "canopy_aerial: the ring's middle is in Golden Gate Park")
ring = [(c[0] + p["radius_m"] * math.sin(j / 64 * math.tau), c[1] - p["radius_m"] * math.cos(j / 64 * math.tau)) for j in range(64)]
out = [q for q in ring if not in_area(q, greens["w158602261"])]
north, south = sum(q[1] < c[1] for q in out), sum(q[1] > c[1] for q in out)
check(north > 0 and south > 0, f"canopy_aerial: the {p['radius_m']:.0f} m ring leaves the park to the north ({north} of 64 points) and the south ({south})")
blob = gzip.open(DATA / "golden-gate-park-canopy.bin.gz").read()
check(blob[:4] == b"EOC2", "canopy_aerial: the park canopy file is EOC2 (its NOTICE's format)")
rec = struct.calcsize("<hhHHHHB")
crowns = [struct.unpack_from("<hhHHHHB", blob, 8 + j * rec)[:2] for j in range(struct.unpack_from("<I", blob, 4)[0])]
within = sum(math.dist(q, c) <= 300 for q in crowns)
print(f"canopy_aerial: {within} of the park's {len(crowns)} crowns (golden-gate-park-canopy.bin.gz) within 300 m of the middle")
check(within >= 400, "canopy_aerial: at least 400 park crowns within 300 m of the middle")

print(f"{len(failures)} checks failed" if failures else "every check passed")
sys.exit(1 if failures else 0)

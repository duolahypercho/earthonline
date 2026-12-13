"""Cook directed rail alignments and boarding points in the city's local metre frame.

    python3 scripts/world-data/build-sf-trains.py [--osm external/osm/SanFrancisco.osm.gz]

The map's rail lines classify ways, but do not encode traversal order or stops.
Here the route relations in that same pinned extract specify both. No schedule
or vertical profile is inferred. See sf-trains.NOTICE.txt for field definitions.
"""
import argparse
import bisect
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
CITY = ROOT / "public/data/sf/sf-city.json.gz"
DATA = ROOT / "native/eo-landmarks/data"
VERSION = "sf-trains-v1"
OSM_URL = "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz"
OSM_SHA256 = "adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
CITY_SHA256 = "f1f41c398c24f6636c593a1aefb14e8e4d016b0a800d8f81d0fe7ad522639f1d"

# One relation in each direction. BART's Blue line follows the common SF trunk.
# Caltrain's local calls at 22nd Street and the county-line station, Bayshore.
ROUTES = {
    "BART": (2851725, 2851727),
    "J": (3433311, 2877693),
    "K": (3433312, 63572),
    "L": (3435875, 2124174),
    "M": (3433314, 91022),
    "N": (3435877, 63223),
    "T": (63250, 3433316),
    "Caltrain": (9605482, 9605484),
}
# Trim the regional services to track nodes at the city approaches, inside
# the Transbay Tube, short of Daly City and just beyond Bayshore's platform.
CLIPS = {
    2851725: (319619355, 257149597),
    2851727: (1172667787, 1213024723),
    9605482: (None, 1343516012),
    9605484: (1343515952, None),
}
# A relation can start at the train's leading end. Keep the adjoining physical
# ways through its platform, including the shared N tracks at Embarcadero.
# Entries are ordered as (prefix, suffix) before orienting the ways.
EXTEND = {
    "J": (((675076115,), (159785610,)), ((247320917,), (675076114,))),
    "K": (((675076115,), (159785610,)), ((247320917,), (675076114,))),
    "L": (((675076115,), (740756377, 247339499)), ((553256988,), (675076114,))),
    "M": (((675076115,), (159784659,)), ((142978471, 740760553), (675076114,))),
    "N": (((427294307,), (740536952,)), ((555973959,), (160312612,))),
    "T": (((1115468659,), (551597288,)), ((551597289,), (1115468660,))),
}
# At West Portal a single boarding edge crosses the mouth of the tunnel.
# Each relation names only one half. Join its other half at the shared edge.
PLATFORM_CONTINUATIONS = {551057111: 678544742, 678544744: 551057106}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def select(path, kind, ids):
    """Read only selected XML elements from the pinned osmium line format.

    Visit relations, their ways, then those ways' nodes. This keeps millions
    of unrelated objects out of memory and is independent of OSM ID ordering.
    """
    prefix = f'<{kind} id="'.encode()
    end = f"</{kind}>".encode()
    wanted = {str(i).encode() for i in ids}
    with io.BufferedReader(gzip.open(path), buffer_size=1 << 20) as stream:
        for line in stream:
            line = line.lstrip()
            if not line.startswith(prefix):
                continue
            ident = line[len(prefix):line.index(b'"', len(prefix))]
            if ident not in wanted:
                continue
            chunk = [line]
            if not line.rstrip().endswith(b"/>"):
                for more in stream:
                    chunk.append(more)
                    if more.lstrip().startswith(end):
                        break
            yield int(ident), ET.fromstringlist(chunk)


def tags(element):
    return {e.attrib["k"]: e.attrib["v"] for e in element.iterfind("tag")}


def load(path):
    for source, expected in [(path, OSM_SHA256), (CITY, CITY_SHA256)]:
        actual = sha256(source)
        if actual != expected:
            raise ValueError(f"{source}: expected SHA-256 {expected}, found {actual}")
    with gzip.open(CITY) as stream:
        meta = json.load(stream)["meta"]
    centre, proj = meta["center"], meta["projection"]
    routes = {}
    way_ids = {w for pairs in EXTEND.values() for pair in pairs for part in pair for w in part}
    way_ids.update(PLATFORM_CONTINUATIONS.values())
    node_ids = set()
    for rid, relation in select(path, "relation", itertools.chain(*ROUTES.values())):
        routes[rid] = members = []
        for m in relation.iterfind("member"):
            kind, ref, role = m.attrib["type"], int(m.attrib["ref"]), m.attrib["role"]
            members.append((kind, ref, role))
            if kind == "way":
                way_ids.add(ref)
            elif kind == "node":
                node_ids.add(ref)
    ways = {}
    for wid, way in select(path, "way", way_ids):
        refs = [int(n.attrib["ref"]) for n in way.iterfind("nd")]
        ways[wid] = tags(way), refs
        node_ids.update(refs)
    points, labels = {}, {}
    for nid, node in select(path, "node", node_ids):
        points[nid] = (
            (float(node.attrib["lon"]) - centre["lon"]) * proj["metersPerDegreeLon"],
            (centre["lat"] - float(node.attrib["lat"])) * proj["metersPerDegreeLat"],
        )
        labels[nid] = tags(node)
    return routes, ways, points, labels


def trace(line, direction, rid, members, ways):
    """Join by node identity, including reverse-digitized ways. Never bridge gaps."""
    route = [w for kind, w, role in members if kind == "way" and not role and w in ways]
    if line in EXTEND:
        first, last = EXTEND[line][direction]
        route = [*first, *route, *last]
    nodes, edges = [], []
    for i, way in enumerate(route):
        attributes, refs = ways[way]
        assert attributes["railway"] in {"subway", "light_rail", "rail"}
        if (not i and refs[0] in ways[route[1]][1]) or (i and nodes[-1] == refs[-1]):
            refs = refs[::-1]
        if i:
            assert nodes[-1] == refs[0], f"relation {rid}: gap before way {way}"
        underground = attributes.get("tunnel", "no") not in {"no", "building_passage", "culvert"} or attributes.get("location") == "underground"
        bridge = attributes.get("bridge", "no") != "no"
        edges.extend(["tunnel" if underground else "bridge" if bridge else "surface"] * (len(refs) - 1))
        nodes.extend(refs[1:] if i else refs)
    start, end = CLIPS.get(rid, (None, None))
    a = nodes.index(start) if start else 0
    b = nodes.index(end) if end else len(nodes) - 1
    assert a < b
    return nodes[a:b + 1], edges[a:b]


def project(p, track, distances):
    """Along-track distance and signed offset (+ right, in x east/z south)."""
    best = (math.inf, 0, 0)
    for i, (a, b) in enumerate(zip(track, track[1:])):
        dx, dz = b[0] - a[0], b[1] - a[1]
        length = distances[i + 1] - distances[i]
        x, z = p[0] - a[0], p[1] - a[1]
        t = min(1.0, max(0.0, (x * dx + z * dz) / (length * length)))
        best = min(best, (math.hypot(x - t * dx, z - t * dz), distances[i] + t * length, (dx * z - dz * x) / length))
    return best[1:]


def boarding(members, nodes, points, labels, ways, distances):
    track = [points[n] for n in nodes]
    # Wheelchair lifts sometimes have a second stop_position, separate from
    # general boarding. Prefer the latter. Keep the wheelchair-only node if
    # it is the sole mapped stop (e.g. the last stop on outbound M).
    stops = {}
    for kind, n, role in members:
        if kind != "node" or not role.startswith("stop") or n not in nodes:
            continue
        label = labels[n]["name"]
        if label == "Right of Way & 18th Street" and any(labels[m].get("name") == "Church Street & 18th Street" for m in nodes):
            label = "Church Street & 18th Street"
        if label == "Wawona Street & 46th Avenue":
            label = "SF ZOO (Wawona Street & 46th Avenue)"
        if label not in stops or labels[n].get("wheelchair") != "designated":
            stops[label] = n

    # Some relations list platforms before their stops. Match spatially on
    # this directed service. Multiple contiguous ways can describe one edge.
    platforms = {n: [] for n in stops.values()}
    for kind, ref, role in members:
        if not role.startswith("platform"):
            continue
        if kind == "way" and ref in ways:
            refs = ways[ref][1]
            if ref in PLATFORM_CONTINUATIONS:
                rest = ways[PLATFORM_CONTINUATIONS[ref]][1]
                assert len(set(refs).intersection(rest)) >= 2
                refs = refs + rest
        elif kind == "node" and ref in points:
            refs = [ref]
        else:
            continue
        if not all(n in points for n in refs):
            continue
        gap, stop = min((math.dist(points[n], points[p]), n) for n in platforms for p in refs)
        # Exclude platforms beyond the clipped service. This is an association
        # radius, not a platform length. Some BART edges are split in three.
        if gap <= 220:
            platforms[stop].append([project(points[p], track, distances) for p in refs])
    result = []
    for label, node in stops.items():
        stop = {"name": label}
        along = distances[nodes.index(node)]
        outlines = platforms[node]
        if outlines:
            # A short raised accessible boarding pad alongside a longer
            # island must not expand it across an intersection.
            runs = [[s for s, _ in outline] for outline in outlines]
            spans = [max(r) - min(r) for r in runs]
            main = max(range(len(spans)), key=spans.__getitem__)
            if sum(off for _, off in outlines[main]) < 0:
                stop["side"] = "left"
            if max(spans) >= 10:
                selected = runs[main]
                if label == "Balboa Park":
                    selected = [s for run in runs for s in run]
                low, high = min(selected), max(selected)
                along = (low + high) / 2
                stop["length"] = round(high - low, 2)
        result.append((along, stop))
    return sorted(result, key=lambda pair: pair[0])


def bake(line, direction, rid, members, ways, points, labels):
    nodes, edges = trace(line, direction, rid, members, ways)
    track = [points[n] for n in nodes]
    steps = [math.dist(a, b) for a, b in zip(track, track[1:])]
    assert min(steps) > 0
    distances = [0.0, *itertools.accumulate(steps)]
    stops = []
    for s, stop in boarding(members, nodes, points, labels, ways, distances):
        # Insert a platform midpoint into the polyline without shifting a
        # portal or replacing a surveyed curve with a shortcut.
        i = bisect.bisect_left(distances, s)
        if i and s - distances[i - 1] < 0.05:
            i -= 1
        elif distances[i] - s >= 0.05:
            t = (s - distances[i - 1]) / (distances[i] - distances[i - 1])
            track.insert(i, tuple(a + t * (b - a) for a, b in zip(track[i - 1], track[i])))
            distances.insert(i, s)
            edges.insert(i, edges[i - 1])
        assert not stops or i > stops[-1]["index"]
        stop["index"] = i
        stops.append(stop)
    spans = {"tunnel": [], "bridge": [], "surface": []}
    start = 0
    for kind, group in itertools.groupby(edges):
        end = start + len(list(group))
        spans[kind].append([start, end])
        start = end
    coords = [[round(x, 2), round(z, 2)] for x, z in track]
    assert start == len(coords) - 1 and all(a != b for a, b in zip(coords, coords[1:]))
    assert len(stops) >= 2
    return dict(line=line, direction=direction, relation=rid, points=coords, tunnels=spans["tunnel"], bridges=spans["bridge"], stops=stops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, default=ROOT / "external/osm/SanFrancisco.osm.gz")
    args = parser.parse_args()
    relations, ways, points, labels = load(args.osm)
    routes = [bake(line, d, rid, relations[rid], ways, points, labels) for line, ids in ROUTES.items() for d, rid in enumerate(ids)]
    target = DATA / "sf-trains.json"
    target.write_text(json.dumps(dict(version=VERSION, routes=routes), separators=(",", ":")) + "\n", encoding="utf-8")
    digest = sha256(target)
    (DATA / "sf-trains.NOTICE.txt").write_text(
        f"""sf-trains.json - directed passenger rail tracks and stops in San Francisco

© OpenStreetMap contributors - https://www.openstreetmap.org/copyright
This Derivative Database is available under the Open Database License (ODbL)
1.0, https://opendatacommons.org/licenses/odbl/1-0/. Keep this attribution and
make derivative databases available under the ODbL for public use.

Source:         {OSM_URL}
Last modified:  2026-11-29T04:16:52Z, retrieved 2026-12-01T04:47:11Z
Source sha256:  {OSM_SHA256}
Projection:     public/data/sf/sf-city.json.gz (sha256 {CITY_SHA256})
Produced by:    scripts/world-data/build-sf-trains.py ({VERSION})
Output sha256:  {digest} (sf-trains.json)

Each route follows the named OSM relation's ordered rail ways, including
adjacent tracks at platforms and the approaches to the city. BART uses
the common San Francisco trunk. Caltrain includes the border stop Bayshore.
Direction 0 is outbound from downtown, southbound for T, BART and Caltrain.
Direction 1 runs the other way. Points are unscaled metres east and south
of the city origin. Tunnel and bridge pairs are inclusive point indices.
Tunnels include underground ways. Bridge spans include movable bridges.

Stops are track indices at projected platform centres where a substantial
platform is mapped, otherwise at mapped stop positions. Length, if present,
is projected platform extent in metres. Side is inferred from the platform
relative to travel, with right implicit and used when no platform is known.
Separate accessible boarding pads at the same stop are combined. This is
a geographic extract, not a timetable or a survey of depth and elevation.
""", encoding="utf-8")
    print(f"{target.relative_to(ROOT)}: {len(routes)} directions, {sum(len(r['stops']) for r in routes)} calls, sha256 {digest}")


if __name__ == "__main__":
    main()

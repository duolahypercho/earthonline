"""Extract the five additional Caltrain islands from the same OSM snapshot as sf-trains."""

import argparse
import gzip
import json
import math
import runpy
from pathlib import Path

rail = runpy.run_path(str(Path(__file__).with_name("build-sf-trains.py")))

# In increasing track order. Tracks 5 and 6 already carry the two live
# services. The first node of each named track is its terminal buffer.
ISLANDS = {
    61555898: (221438204, 26189869),
    61555893: (37311836, 608569200),
    61555863: (37311641, 26189882),
    61555859: (37311331, 26189889),
    61555848: (37311419, 37311502),
}


def at(points, distance):
    for i, q in enumerate(points[1:]):
        p = points[i]
        length = math.dist(p, q)
        if distance <= length:
            return [round(x + (y - x) * distance / length, 3) for x, y in zip(p, q)]
        distance -= length
    raise ValueError("Beyond track end")


def limit(track, platform):
    # Project the far end of the boarding polygon along the track.
    a, b = track[:2]
    length = math.dist(a, b)
    dx, dz = [(y - x) / length for x, y in zip(a, b)]
    end = max((x - a[0]) * dx + (z - a[1]) * dz for x, z in platform)
    # A sub-metre discrepancy at the mapped end node must not create a
    # sliver of roof and a second set of columns.
    return length if abs(length - end) < 1 else end


def approach(nodes, points, stops, end, start):
    """Continue along this way only, from the exact last span to its first turnout."""
    result = [start]
    along = 0.0
    for i, b in enumerate(nodes[1:]):
        along += math.dist(points[nodes[i]], points[b])
        if along <= end:
            continue
        point = [round(v, 3) for v in points[b]]
        if point != result[-1]:
            result.append(point)
        if b in stops:
            break
    assert len(result) >= 2
    return result


def extract(path):
    for source, digest in [
        (path, rail["OSM_SHA256"]),
        (rail["CITY"], rail["CITY_SHA256"]),
    ]:
        if rail["sha256"](source) != digest:
            raise ValueError(f"{source}: unverified input")
    with gzip.open(rail["CITY"]) as stream:
        meta = json.load(stream)["meta"]
    center, projection = meta["center"], meta["projection"]
    ids = set(ISLANDS).union(*ISLANDS.values())
    ways, tags = {}, {}
    for wid, way in rail["select"](path, "way", ids):
        ways[wid] = [int(n.attrib["ref"]) for n in way.iterfind("nd")]
        tags[wid] = rail["tags"](way)
    points, stops = {}, set()
    for nid, node in rail["select"](path, "node", set().union(*ways.values())):
        if rail["tags"](node).get("railway") in {"switch", "buffer_stop"}:
            stops.add(nid)
        points[nid] = (
            (float(node.attrib["lon"]) - center["lon"])
            * projection["metersPerDegreeLon"],
            (center["lat"] - float(node.attrib["lat"]))
            * projection["metersPerDegreeLat"],
        )
    for platform, tracks in ISLANDS.items():
        numbers = list(map(int, tags[platform]["ref"].split(";")))
        assert (
            tags[platform]["railway"] == "platform"
            and ways[platform][0] == ways[platform][-1]
        )
        assert len(numbers) == len(tracks)
        for n, wid in zip(numbers, tracks):
            assert tags[wid]["railway"] == "rail"
            assert tags[wid]["gauge"] == "1435"
            assert tags[wid]["electrified"] == "contact_line"
            assert tags[wid]["name"].rstrip(")").endswith(f"Track {n}")
        polygon, *paths = [[points[i] for i in ways[w]] for w in (platform, *tracks)]
        ends = [limit(track, polygon) for track in paths]
        # Share the island cross-sections at the measured bend in track 1.
        fractions = {0, 1}
        for track, length in zip(paths, ends):
            first = math.dist(*track[:2])
            if first < length:
                assert first + math.dist(*track[1:3]) > length
                fractions.add(first / length)
        spans = [
            [at(track, t * length) for track, length in zip(paths, ends)]
            for t in sorted(fractions)
        ]
        assert all(5 < math.dist(a, b) < 9 for a, b in spans)
        approaches = [
            approach(ways[wid], points, stops, end, start)
            for wid, end, start in zip(tracks, ends, spans[-1])
        ]
        yield {
            "platform": platform,
            "ways": tracks,
            "numbers": numbers,
            "spans": spans,
            "approaches": approaches,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--osm", type=Path, default=rail["ROOT"] / "external/osm/SanFrancisco.osm.gz"
    )
    islands = list(extract(parser.parse_args().osm))
    output = rail["DATA"] / "sf-terminal.json"
    output.write_text(json.dumps(islands, indent=2) + "\n")
    output.with_suffix(
        ".NOTICE.txt"
    ).write_text(f"""sf-terminal.json - San Francisco 4th & King Caltrain terminal

© OpenStreetMap contributors - https://www.openstreetmap.org/copyright
This Derivative Database is available under the Open Database License (ODbL)
1.0, https://opendatacommons.org/licenses/odbl/1-0/. Keep this attribution and
make derivative databases available under the ODbL for public use.

Source:         {rail["OSM_URL"]}
Last modified:  2026-11-29T04:16:52Z, retrieved 2026-12-01T04:47:11Z
Source sha256:  {rail["OSM_SHA256"]}
Projection:     public/data/sf/sf-city.json.gz (sha256 {rail["CITY_SHA256"]})
Produced by:    scripts/world-data/build-sf-terminal.py
Output sha256:  {rail["sha256"](output)} (sf-terminal.json)

Platform and rail way IDs identify five mapped islands and their numbered
tracks. Each span pairs coordinates on those ways, in unscaled metres east
and south of the sf-city origin. Tracks run from the buffers to the projected
end of each boarding polygon, snapped to a track node within one metre.
Each approach follows its numbered way from the last span through the first
mapped switch, in the same track order and coordinate frame as the spans.
Shared switch nodes have identical endpoints. No elevation is inferred.
Tracks 5 and 6 are in sf-trains.json. Further yard leads are outside this extract.
""")


if __name__ == "__main__":
    main()

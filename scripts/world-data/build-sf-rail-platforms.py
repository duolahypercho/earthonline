"""List the street-running rail platforms (boarding islands) of San Francisco.

The city file carries the rail ways but no platform, so the streetcar and
light-rail stops in the street (the boarding islands beside the tracks) are
not drawn. This table gives every OpenStreetMap platform way that serves a
tram or light rail: a closed way tagged `public_transport=platform` or
`railway=platform`, with `tram=yes`, `light_rail=yes` or `railway=platform`,
and not below ground (`level` < 0, `location=underground`, `tunnel` or
`indoor`). Each row keeps the ring in the city file's local metre frame and
the tags that say what stands on it.

Source: the pinned BBBike San Francisco OSM XML extract (ODbL 1.0), by default
external/osm/SanFrancisco.osm.gz (`--osm PATH` overrides). The projection is
the city file's (sf-city.json.gz meta.projection: x east, z south, metres
from meta.center). No names are carried; the OSM `ref` (the operator's stop
code where mapped) is.

Writes native/eo-landmarks/data/sf-rail-platforms.json and its NOTICE.

  python3 scripts/world-data/build-sf-rail-platforms.py [--osm PATH]
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

VERSION = "sf-rail-platforms-v1"
OSM_SHA256 = "adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
OSM_URL = "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz"
CITY_SHA256 = "f1f41c398c24f6636c593a1aefb14e8e4d016b0a800d8f81d0fe7ad522639f1d"
root = Path(__file__).resolve().parents[2]
out_dir = root / "native/eo-landmarks/data"
city_path = root / "public/data/sf/sf-city.json.gz"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def level(t):
    try:
        return min(float(v) for v in t.get("level", "0").split(";"))
    except ValueError:
        return 0.0


def is_rail_platform(t):
    platform = t.get("public_transport") == "platform" or t.get("railway") == "platform"
    rail = t.get("tram") == "yes" or t.get("light_rail") == "yes" or t.get("railway") == "platform"
    below = level(t) < 0 or t.get("location") == "underground" or t.get("tunnel", "no") != "no" or t.get("indoor", "no") != "no"
    return platform and rail and not below


def yes(t, *keys):
    """1 when any key is yes, 0 when one is no, -1 when none is mapped."""
    vals = [t.get(k) for k in keys if k in t]
    if any(v == "yes" for v in vals):
        return 1
    if any(v == "no" for v in vals):
        return 0
    return -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm", type=Path, default=root / "external/osm/SanFrancisco.osm.gz")
    args = ap.parse_args()
    digest = sha256(args.osm)
    assert digest == OSM_SHA256, f"{args.osm}: SHA-256 {digest} is not the pinned {OSM_SHA256}"
    city_digest = sha256(city_path)
    assert city_digest == CITY_SHA256, f"{city_path}: SHA-256 {city_digest} is not the pinned {CITY_SHA256}"
    with gzip.open(city_path) as f:
        meta = json.load(f)["meta"]
    lat0, lon0 = meta["center"]["lat"], meta["center"]["lon"]
    mlat, mlon = meta["projection"]["metersPerDegreeLat"], meta["projection"]["metersPerDegreeLon"]

    nodes, ways = {}, []
    with gzip.open(args.osm) as stream:
        for _, el in ET.iterparse(stream, events=("end",)):
            if el.tag == "node":
                nodes[el.attrib["id"]] = (float(el.attrib["lat"]), float(el.attrib["lon"]))
                el.clear()
            elif el.tag == "way":
                t = {c.attrib["k"]: c.attrib["v"] for c in el.iterfind("tag")}
                if is_rail_platform(t):
                    nds = [c.attrib["ref"] for c in el.iterfind("nd")]
                    ways.append((int(el.attrib["id"]), t, nds))
                el.clear()
            elif el.tag == "relation":
                el.clear()

    rows, open_ways, missing_nodes = [], [], []
    for wid, t, nds in sorted(ways):
        if len(nds) < 4 or nds[0] != nds[-1]:
            open_ways.append(wid)
            continue
        if any(n not in nodes for n in nds):
            missing_nodes.append(wid)
            continue
        ring = []
        for n in nds[:-1]:
            lat, lon = nodes[n]
            ring += [round((lon - lon0) * mlon, 2), round((lat0 - lat) * mlat, 2)]
        modes = "+".join(m for m in ("tram", "light_rail", "bus") if t.get(m) == "yes") or t.get("railway", "")
        rows.append([wid, modes, yes(t, "shelter", "covered"), yes(t, "bench"), yes(t, "tactile_paving"), t.get("wheelchair", ""), t.get("ref", ""), ring])

    doc = {
        "version": VERSION,
        "source": {"osm": OSM_URL, "sha256": OSM_SHA256, "city": "public/data/sf/sf-city.json.gz", "citySha256": CITY_SHA256},
        "frame": {"centerLat": lat0, "centerLon": lon0, "metersPerDegreeLat": mlat, "metersPerDegreeLon": mlon},
        "fields": [
            "OSM way id",
            "modes (tram, light_rail, bus joined by +; else the railway value)",
            "shelter or covered (1 yes, 0 no, -1 not mapped)",
            "bench (1, 0, -1)",
            "tactile_paving (1, 0, -1)",
            "wheelchair (OSM value)",
            "ref (OSM value: the operator's stop code where mapped)",
            "ring, flat x z pairs in the city file's local frame (x east, z south, m), not closed",
        ],
        "platforms": rows,
        "openWays": open_ways,
        "missingNodes": missing_nodes,
    }
    target = out_dir / "sf-rail-platforms.json"
    target.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    out_sha = sha256(target)
    (out_dir / "sf-rail-platforms.NOTICE.txt").write_text(
        "sf-rail-platforms.json - San Francisco street rail platforms (boarding islands)\n\n"
        "Contains information from OpenStreetMap, which is made available here under the\n"
        "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
        "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n\n"
        f"Source extract: {OSM_URL}\n"
        f"Source sha256:  {OSM_SHA256}\n"
        f"City file:      public/data/sf/sf-city.json.gz (sha256 {CITY_SHA256}), for its projection\n"
        f"Produced by:    scripts/world-data/build-sf-rail-platforms.py ({VERSION})\n"
        f"Output sha256:  {out_sha} (sf-rail-platforms.json)\n\n"
        "This file is a Derivative Database of OpenStreetMap: the closed platform ways that serve a\n"
        "tram or light rail above ground, their shelter, bench, tactile paving, wheelchair and ref tags,\n"
        "and their rings projected into the city file's frame. No names are carried. Any public use\n"
        "must keep this attribution and share derivative databases under the ODbL.\n\n"
        f"Kept: {len(rows)} platforms; {len(open_ways)} open platform ways and {len(missing_nodes)} with nodes\n"
        "outside the extract left out.\n"
    )
    print(f"{target.relative_to(root)}: {len(rows)} platforms, {len(open_ways)} open, {len(missing_nodes)} missing nodes, sha256 {out_sha}")


if __name__ == "__main__":
    main()

"""List the rail ways of sf-city.json.gz that run underground.

The city file's `railWays` carry each OSM way's id, `railway` value and line
but not its tunnel tags, so a consumer cannot tell the Central Subway under
Stockton Street, or the Muni Metro under Market Street, from the surface
streetcar tracks beside them. This table gives each underground way: one
tagged `tunnel=yes` (any tunnel value but `no`, `building_passage` and
`culvert`) or `location=underground`, with its `railway` value and `layer`.

Source: the pinned BBBike San Francisco OSM XML extract (ODbL 1.0), by default
external/osm/SanFrancisco.osm.gz (`--osm PATH` overrides). Only ways whose id
is in the pinned city file's `railWays` are kept. No names are carried.

Writes native/eo-landmarks/data/sf-rail-tunnels.json and its NOTICE (the
landmarks crate compiles the table in, as it does ferry-building.json).

  python3 scripts/world-data/build-sf-rail-tunnels.py [--osm PATH]
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

VERSION = "sf-rail-tunnels-v1"
OSM_SHA256 = "adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
OSM_URL = "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz"
CITY_SHA256 = "f1f41c398c24f6636c593a1aefb14e8e4d016b0a800d8f81d0fe7ad522639f1d"
root = Path(__file__).resolve().parents[2]
out_dir = root / "native/eo-landmarks/data"
city_path = root / "public/data/sf/sf-city.json.gz"
# tunnel values that are not underground: a passage through a building at grade, a culvert under a road.
NOT_UNDERGROUND = {"no", "building_passage", "culvert"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def underground(t):
    tunnel = t.get("tunnel", "no")
    return tunnel not in NOT_UNDERGROUND or t.get("location") == "underground"


def layer(t):
    try:
        return int(t.get("layer", "0"))
    except ValueError:
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm", type=Path, default=root / "external/osm/SanFrancisco.osm.gz")
    args = ap.parse_args()
    digest = sha256(args.osm)
    assert digest == OSM_SHA256, f"{args.osm}: SHA-256 {digest} is not the pinned {OSM_SHA256}"
    city_digest = sha256(city_path)
    assert city_digest == CITY_SHA256, f"{city_path}: SHA-256 {city_digest} is not the pinned {CITY_SHA256}"
    with gzip.open(city_path) as f:
        city = json.load(f)
    rail = {str(w["id"]): w["railway"] for w in city["railWays"]}

    found, tags = set(), {}
    with gzip.open(args.osm) as stream:
        for _, el in ET.iterparse(stream, events=("end",)):
            if el.tag == "way":
                wid = el.attrib["id"]
                if wid in rail:
                    found.add(wid)
                    t = {c.attrib["k"]: c.attrib["v"] for c in el.iterfind("tag")}
                    if underground(t):
                        tags[wid] = t
                el.clear()
            elif el.tag in ("node", "relation"):
                el.clear()
    missing = sorted(set(rail) - found, key=int)
    ways = [[int(wid), rail[wid], tags[wid].get("tunnel", ""), tags[wid].get("location", ""), layer(tags[wid])] for wid in sorted(tags, key=int)]

    doc = {
        "version": VERSION,
        "source": {"osm": OSM_URL, "sha256": OSM_SHA256, "city": "public/data/sf/sf-city.json.gz", "citySha256": CITY_SHA256},
        "fields": ["OSM way id (sf-city railWays id)", "railway (city file value)", "tunnel (OSM value)", "location (OSM value)", "layer (OSM value, 0 when not mapped)"],
        "ways": ways,
        "notInExtract": [int(w) for w in missing],
    }
    target = out_dir / "sf-rail-tunnels.json"
    target.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    out_sha = sha256(target)
    by = {}
    for w in ways:
        by[w[1]] = by.get(w[1], 0) + 1
    (out_dir / "sf-rail-tunnels.NOTICE.txt").write_text(
        "sf-rail-tunnels.json - San Francisco rail ways that run underground\n\n"
        "Contains information from OpenStreetMap, which is made available here under the\n"
        "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
        "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n\n"
        f"Source extract: {OSM_URL}\n"
        f"Source sha256:  {OSM_SHA256}\n"
        f"City file:      public/data/sf/sf-city.json.gz (sha256 {CITY_SHA256})\n"
        f"Produced by:    scripts/world-data/build-sf-rail-tunnels.py ({VERSION})\n"
        f"Output sha256:  {out_sha} (sf-rail-tunnels.json)\n\n"
        "This file is a Derivative Database of OpenStreetMap: the tunnel, location and layer tags of\n"
        "the rail ways listed in sf-city.json.gz railWays, kept where the way runs underground\n"
        "(tunnel other than no, building_passage or culvert, or location=underground). No names are\n"
        "carried. Any public use must keep this attribution and share derivative databases under the ODbL.\n\n"
        f"Kept: {len(ways)} underground ways of {len(rail)} city rail ways ("
        + ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
        + f"); {len(missing)} city rail ways not in the extract.\n"
    )
    print(f"{target.relative_to(root)}: {len(ways)} underground ways of {len(rail)}, {len(missing)} not in the extract, sha256 {out_sha}")


if __name__ == "__main__":
    main()

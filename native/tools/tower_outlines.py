#!/usr/bin/env python3
"""Cut tower outlines the city file lacks out of the OpenStreetMap extract
into native/assets/sf-tower-outlines.json (read by eo-data under
--tower-heights). Each row below is one OSM way with its own tower outline.

    python3 native/tools/tower_outlines.py SanFrancisco.osm.gz TOWERS_JSON
"""
import gzip, json, os, sys
import xml.etree.ElementTree as ET

# (name in the tower table, OSM way of the tower's own outline)
WAYS = [
    ("One Rincon Hill", "944990390"),
    ("The Harrison", "944990391"),
    ("Spear Tower", "132238423"),
    ("Steuart Tower", "132238431"),
    ("LUMINA I", "421816060"),
    ("LUMINA II", "421816059"),
    ("Hilton San Francisco Union Square", "79375246"),
    ("Hilton San Francisco Union Square Tower II", "436647632"),
    ("St. Regis Museum Tower", "436648187"),
    ("San Francisco Marriott Marquis", "436648569"),
    ("Fairmont San Francisco", "436477702"),
]
# the game's frame: x east, z south, metres (eo-data geo.rs)
LAT0, LON0, M_LAT, M_LON = 37.778, -122.4194, 110574.0, 87986.24747640654
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sf-tower-outlines.json")


def main(osm, towers):
    with open(towers) as f:
        table = {r["name"]: r for r in json.load(f)}
    wanted = {way for _, way in WAYS}
    nodes, ways = {}, {}
    with gzip.open(osm) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == "node":
                nodes[el.get("id")] = (float(el.get("lat")), float(el.get("lon")))
                el.clear()
            elif el.tag == "way":
                if el.get("id") in wanted:
                    ways[el.get("id")] = [n.get("ref") for n in el.findall("nd")]
                el.clear()
    out = []
    for name, way in WAYS:
        row = table.get(name)
        refs = ways.get(way)
        if not row or not refs or not row.get("height_m"):
            print(f"left out: {name}")
            continue
        points = []
        for ref in refs[:-1] if refs[0] == refs[-1] else refs:
            lat, lon = nodes[ref]
            points += [round((lon - LON0) * M_LON, 2), round((LAT0 - lat) * M_LAT, 2)]
        out.append({"id": way, "name": name, "height_m": row["height_m"], "points": points,
                    "source": f"outline https://www.openstreetmap.org/way/{way} (ODbL); height: the tower table"})
    with open(OUT, "w") as f:
        json.dump({"towers": out}, f, indent=1)
        f.write("\n")
    print(f"{len(out)} outlines -> {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

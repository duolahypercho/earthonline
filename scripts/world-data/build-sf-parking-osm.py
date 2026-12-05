"""Bake the parking OpenStreetMap maps beyond the lot outlines of sf-lots-parks:
the street parking on each side of a street (parallel, diagonal or
perpendicular, in the lane, on the kerb or in a bay, and its restriction), the
individually mapped stalls, the garage entrances, the car parks mapped as a
single point and the parking buildings mapped without a car park.

Source: the pinned BBBike San Francisco OSM XML extract (ODbL 1.0), by default
external/osm/SanFrancisco.osm.gz (`--osm PATH` overrides). Only features whose
middle lies in the city box of sf-lots-parks (`lotsBbox`) are kept. No names
are carried.

Writes public/data/sf/sf-parking-osm.json.gz and its NOTICE, positions in the
city file's local metre frame (sf-city.json.gz `meta`: x east, z south).

  python3 scripts/world-data/build-sf-parking-osm.py [--osm PATH]
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

VERSION = "sf-parking-osm-v1"
OSM_SHA256 = "adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
OSM_URL = "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz"
root = Path(__file__).resolve().parents[2]
out_dir = root / "public/data/sf"
STREETS = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service",
           "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
ORIENT = ["", "parallel", "diagonal", "perpendicular"]
# Where the cars stand (new schema values; the old schema's parking:lane:<side>:<orientation> values mapped onto them).
POSITION = ["", "lane", "street_side", "on_kerb", "half_on_kerb", "shoulder", "separate"]
OLD_POSITION = {"on_street": "lane", "half_on_kerb": "half_on_kerb", "on_kerb": "on_kerb", "painted_area_only": "lane",
                "lay_by": "street_side", "street_side": "street_side", "shoulder": "shoulder"}
NO_PARKING = {"no", "no_parking", "no_stopping", "no_standing", "fire_lane"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def side(t, s):
    """One side's parking: [1 parks / 0 explicitly none / -1 not mapped, orientation, position, restriction, fee, maxstay]."""
    keys = (f"parking:{s}", "parking:both")
    new = next((t[k] for k in keys if k in t), None)
    old = next((t[k] for k in (f"parking:lane:{s}", "parking:lane:both") if k in t), None)
    sub = lambda name: next((t[f"{k}:{name}"] for k in keys if f"{k}:{name}" in t), "")
    if new is not None:
        present = 0 if new in NO_PARKING else 1 if new in POSITION[1:5] or new == "yes" else -1 if new == "separate" else 1
        orient = sub("orientation")
        pos = new if new in POSITION else ""
        restriction = sub("restriction")
        fee, maxstay = sub("fee"), sub("maxstay")
    elif old is not None:
        cond = next((t[k] for k in (f"parking:condition:{s}", "parking:condition:both") if k in t), "")
        present = 0 if old in NO_PARKING or cond in NO_PARKING else -1 if old == "separate" else 1
        orient = old if old in ORIENT else ""
        oldpos = next((t[f"parking:lane:{k}:{old}"] for k in (s, "both") if f"parking:lane:{k}:{old}" in t), "")
        pos = OLD_POSITION.get(oldpos, "lane" if present == 1 else "")
        restriction = old if old in NO_PARKING else cond if cond in NO_PARKING or cond in ("loading", "disabled", "residents", "customers", "private") else ""
        fee = "yes" if cond == "ticket" else "no" if cond == "free" else ""
        maxstay = next((t[k] for k in (f"parking:condition:{s}:maxstay", "parking:condition:both:maxstay") if k in t), "")
    else:
        return None
    if present == 1 and restriction in NO_PARKING:  # a lane or bay where no car may stand (parking:left=lane + restriction=no_stopping)
        present = 0
    return [present, ORIENT.index(orient) if orient in ORIENT else 0, POSITION.index(pos) if pos in POSITION else 0, restriction[:24], fee[:8], maxstay[:16]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--osm", type=Path, default=root / "external/osm/SanFrancisco.osm.gz")
    args = ap.parse_args()
    digest = sha256(args.osm)
    assert digest == OSM_SHA256, f"{args.osm}: SHA-256 {digest} is not the pinned {OSM_SHA256}"
    city = json.load(gzip.open(root / "public/data/sf/sf-city.json.gz"))["meta"]
    lots_meta = json.load(gzip.open(root / "public/data/sf/sf-lots-parks.json.gz"))["meta"]
    box = lots_meta["lotsBbox"]
    c_lat, c_lon = city["center"]["lat"], city["center"]["lon"]
    m_lat, m_lon = city["projection"]["metersPerDegreeLat"], city["projection"]["metersPerDegreeLon"]
    pad = 0.003  # keep the nodes of ways that cross the box's edge
    local = lambda lon, lat: (round((lon - c_lon) * m_lon, 2), round((c_lat - lat) * m_lat, 2))
    inside_ll = lambda lat, lon: box["minLat"] <= lat <= box["maxLat"] and box["minLon"] <= lon <= box["maxLon"]
    xmin, zmin = local(box["minLon"], box["maxLat"])
    xmax, zmax = local(box["maxLon"], box["minLat"])
    inside = lambda x, z: xmin <= x <= xmax and zmin <= z <= zmax

    pos = {}
    points, entrances, stalls, streets, outlines = [], [], [], [], []
    with gzip.open(args.osm) as stream:
        for _, el in ET.iterparse(stream, events=("end",)):
            if el.tag not in ("node", "way", "relation"):
                continue
            t = {x.attrib["k"]: x.attrib["v"] for x in el.iterfind("tag")}
            if el.tag == "node":
                lat, lon = float(el.attrib["lat"]), float(el.attrib["lon"])
                if box["minLat"] - pad <= lat <= box["maxLat"] + pad and box["minLon"] - pad <= lon <= box["maxLon"] + pad:
                    pos[el.attrib["id"]] = local(lon, lat)
                    a = t.get("amenity")
                    if inside_ll(lat, lon) and a in ("parking", "parking_entrance", "parking_space"):
                        x, z = pos[el.attrib["id"]]
                        if a == "parking":
                            points.append([x, z, t.get("parking", ""), int(t["capacity"]) if t.get("capacity", "").isdigit() else -1, t.get("access", ""), t.get("fee", "")])
                        elif a == "parking_entrance":
                            entrances.append([x, z, t.get("parking", ""), t.get("access", "")])
                        else:
                            stalls.append([t.get("parking_space", ""), int(t["capacity"]) if t.get("capacity", "").isdigit() else 1, t.get("access", ""), [x, z]])
            elif el.tag == "way" and t:
                a, hw, bld = t.get("amenity"), t.get("highway"), t.get("building")
                stall = a == "parking_space"
                street = hw in STREETS and any(k.startswith("parking:") for k in t)
                outline = bld == "parking" and a != "parking"
                if stall or street or outline:
                    pts = [pos[n.attrib["ref"]] for n in el.iterfind("nd") if n.attrib["ref"] in pos]
                    if len(pts) >= 2:
                        mx, mz = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
                        if inside(mx, mz):
                            flat = [v for p in pts for v in p]
                            if stall and len(pts) >= 3:
                                stalls.append([t.get("parking_space", ""), int(t["capacity"]) if t.get("capacity", "").isdigit() else 1, t.get("access", ""), flat])
                            if street:
                                left, right = side(t, "left"), side(t, "right")
                                if left or right:
                                    streets.append([int(el.attrib["id"]), hw, left, right, flat])
                            if outline and len(pts) >= 3:
                                outlines.append([int(el.attrib["id"]), int(t["building:levels"]) if t.get("building:levels", "").isdigit() else -1, flat])
            el.clear()

    doc = {
        "version": VERSION,
        "source": {"osm": OSM_URL, "sha256": OSM_SHA256},
        "streets": streets,
        "stalls": stalls,
        "entrances": entrances,
        "points": points,
        "garageOutlines": outlines,
        "fields": {
            "streets": ["OSM way id (sf-city roads id)", "highway", "left side", "right side (null: not mapped; sides are relative to the way's direction)", "line (flat x z)"],
            "side": ["1 cars park / 0 mapped as no parking / -1 mapped separately", "orientation (index into orientation)", "position (index into position)", "restriction (OSM value)", "fee (OSM value)", "maxstay (OSM value)"],
            "orientation": ORIENT,
            "position": POSITION,
            "stalls": ["parking_space kind (OSM value; '' a plain stall)", "capacity", "access", "outline (flat x z) or [x, z] for a stall mapped as a point"],
            "entrances": ["x", "z", "parking kind (underground, multi-storey ...)", "access"],
            "points": ["x", "z", "parking kind", "capacity (-1 unknown)", "access", "fee"],
            "garageOutlines": ["OSM way id", "levels (-1 unknown)", "outline (flat x z)"],
        },
    }
    bio = io.BytesIO()
    with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(doc, separators=(",", ":")).encode())
    target = out_dir / "sf-parking-osm.json.gz"
    target.write_bytes(bio.getvalue())
    out_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    sides = [s for w in streets for s in (w[2], w[3]) if s]
    parks = [s for s in sides if s[0] == 1]
    count = lambda i: sum(1 for s in parks if s[1] == i)
    (out_dir / "sf-parking-osm.NOTICE.txt").write_text(
        "sf-parking-osm.json.gz - San Francisco street parking, mapped stalls, garage entrances and point car parks\n\n"
        "Contains information from OpenStreetMap, which is made available here under the\n"
        "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
        "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n\n"
        f"Source extract: {OSM_URL}\n"
        f"Source sha256:  {OSM_SHA256}\n"
        f"Produced by:    scripts/world-data/build-sf-parking-osm.py ({VERSION})\n"
        f"Output sha256:  {out_sha} (sf-parking-osm.json.gz)\n\n"
        "This file is a Derivative Database of OpenStreetMap: the parking:* tags of the streets\n"
        "(both the parking:left/right/both and the older parking:lane schemas), amenity=parking_space,\n"
        "amenity=parking_entrance, amenity=parking mapped as a node, and building=parking not mapped as a\n"
        "car park, inside the city box of sf-lots-parks.json.gz (lotsBbox), re-projected to world metres.\n"
        "No names are carried. Any public use must keep this attribution and share derivative databases\n"
        "under the ODbL.\n\n"
        f"Kept: {len(streets)} streets with parking mapped on {len(sides)} sides ({len(parks)} where cars park: "
        f"{count(1)} parallel, {count(2)} diagonal, {count(3)} perpendicular, {count(0)} orientation not mapped; "
        f"{sum(1 for s in sides if s[0] == 0)} mapped as no parking); {len(stalls)} mapped stalls; {len(entrances)} garage entrances; "
        f"{len(points)} car parks mapped as a point; {len(outlines)} parking buildings without a car park.\n"
    )
    print(f"{len(streets)} streets ({len(sides)} sides, {len(parks)} parking), {len(stalls)} stalls, {len(entrances)} entrances, "
          f"{len(points)} points, {len(outlines)} outlines; {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()

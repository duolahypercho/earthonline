"""Bake the plan of the underground subway stations from OpenStreetMap's indoor
mapping: for each station, its outline, and per level the floor areas, rooms,
corridors and walls, the platforms, the stair and escalator runs and the
shafts that join the levels, the elevators, the fare-gate lines, the street
entrances and the track centre lines that run through it.

Stations: Embarcadero (Muni Metro and BART share one box under Market Street:
OSM level -1 the concourse, -2 the Muni Metro platform, -3 the BART platform).

Source: the pinned BBBike San Francisco OSM XML extract (ODbL 1.0), by default
external/osm/SanFrancisco.osm.gz (`--osm PATH` overrides). No names of
businesses are carried; a station keeps its own name, an entrance its ref.

Writes native/eo-landmarks/data/sf-subway.json and its NOTICE, positions in
the city file's local metre frame (sf-city.json.gz `meta`: x east, z south),
unscaled (the game applies the ground-plan scale).

  python3 scripts/world-data/build-sf-subway.py [--osm PATH]
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

VERSION = "sf-subway-v1"
OSM_SHA256 = "adf13b0a70df1c2d0134bf305a52d7589f0e8cd2d9ef3a06646102e60346c7ef"
OSM_URL = "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz"
CITY_SHA256 = "f1f41c398c24f6636c593a1aefb14e8e4d016b0a800d8f81d0fe7ad522639f1d"
root = Path(__file__).resolve().parents[2]
out_dir = root / "native/eo-landmarks/data"
city_path = root / "public/data/sf/sf-city.json.gz"
# The stations: name, the OSM way of the underground station box, how far past
# the box the station's own features may reach (m), and how far past it the
# street entrances and the tracks are kept (m).
STATIONS = [{"name": "Embarcadero", "outline": "773030142", "reach_m": 25.0, "entrance_m": 90.0, "track_m": 160.0}]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def levels(v):
    """OSM `level` value ("-1", "-1;0", "-2;-1") to a sorted list of floats; [] when absent or unreadable."""
    out = []
    for part in (v or "").split(";"):
        try:
            out.append(float(part))
        except ValueError:
            return []
    return sorted(out)


def inside(p, poly):
    x, z = p
    c = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, zi = poly[i]
        xj, zj = poly[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            c = not c
        j = i
    return c


def seg_dist(p, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dz * dz or 1e-12
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2))
    return math.hypot(a[0] + t * dx - p[0], a[1] + t * dz - p[1])


def dist_to_poly(p, poly):
    if inside(p, poly):
        return 0.0
    return min(seg_dist(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def flat(pts):
    return [round(v, 2) for q in pts for v in q]


def kind_of(t):
    """What a way is to a station, or None."""
    if t.get("railway") == "platform" or (t.get("public_transport") == "platform" and "level" in t):
        return "platform"
    if t.get("highway") == "steps":
        return "escalator" if t.get("conveying") else "steps"
    if t.get("conveying"):
        return "escalator"
    if t.get("highway") == "elevator" or t.get("elevator") == "yes":
        return "elevator"
    if t.get("barrier") in ("turnstile", "fare_gate") or "fare" in t.get("barrier", ""):
        return "faregate"
    if t.get("indoor") == "wall":
        return "wall"
    if t.get("indoor") in ("room", "corridor", "area", "yes"):
        return t["indoor"] if t["indoor"] != "yes" else "area"
    if t.get("highway") in ("footway", "corridor") and ("level" in t):
        return "path"
    return None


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
    proj, origin = city["meta"]["projection"], city["meta"]["center"]
    to_xz = lambda lat, lon: ((lon - origin["lon"]) * proj["metersPerDegreeLon"], (origin["lat"] - lat) * proj["metersPerDegreeLat"])
    rail_ids = {str(w["id"]) for w in city["railWays"]}
    tunnels = {str(w[0]) for w in json.load(open(root / "native/eo-landmarks/data/sf-rail-tunnels.json"))["ways"]}

    # One pass: every node's position and tags, and every way.
    nodes, ntags, ways = {}, {}, []
    with gzip.open(args.osm) as stream:
        for _, el in ET.iterparse(stream, events=("end",)):
            if el.tag == "node":
                nodes[el.attrib["id"]] = to_xz(float(el.attrib["lat"]), float(el.attrib["lon"]))
                t = {c.attrib["k"]: c.attrib["v"] for c in el.iterfind("tag")}
                if t:
                    ntags[el.attrib["id"]] = t
                el.clear()
            elif el.tag == "way":
                t = {c.attrib["k"]: c.attrib["v"] for c in el.iterfind("tag")}
                nd = [c.attrib["ref"] for c in el.iterfind("nd")]
                ways.append((el.attrib["id"], t, nd))
                el.clear()
            elif el.tag == "relation":
                el.clear()
    wmap = {w[0]: w for w in ways}

    stations = []
    for spec in STATIONS:
        _, ot, ond = wmap[spec["outline"]]
        outline = [nodes[n] for n in ond if n in nodes]
        if outline[0] == outline[-1]:
            outline = outline[:-1]
        near = lambda p, m: dist_to_poly(p, outline) <= m
        lv = {}
        platforms, connectors, faregates, tracks, paths = [], [], [], [], []
        for wid, t, nd in ways:
            pts = [nodes[n] for n in nd if n in nodes]
            if len(pts) < 2 or wid == spec["outline"]:
                continue
            if wid in rail_ids and t.get("railway") in ("subway", "light_rail", "rail"):
                if any(near(p, spec["track_m"]) for p in pts):
                    tracks.append({"osm": int(wid), "railway": t["railway"], "tunnel": wid in tunnels, "level": levels(t.get("level")) or None,
                                   "layer": int(t["layer"]) if t.get("layer", "").lstrip("-").isdigit() else 0, "line": flat(pts)})
                continue
            k = kind_of(t)
            ls = levels(t.get("level"))
            if not k or not ls or max(ls) > 0 or min(ls) >= 0 and k not in ("steps", "escalator", "elevator"):
                continue
            if not all(near(p, spec["reach_m"]) for p in pts):
                continue
            closed = nd[0] == nd[-1] and len(pts) >= 4
            geom = flat(pts[:-1] if closed else pts)
            rec = {"osm": int(wid), "levels": ls, "closed": closed, "pts": geom}
            if k == "platform":
                rec["ref"] = t.get("ref", "")
                platforms.append(rec)
            elif k in ("steps", "escalator", "elevator"):
                rec["kind"] = k
                if t.get("incline"):
                    rec["incline"] = t["incline"]
                if t.get("conveying"):
                    rec["conveying"] = t["conveying"]
                connectors.append(rec)
            elif k == "faregate":
                faregates.append(rec)
            elif k == "path":
                paths.append(rec)
            elif len(ls) > 1 and k == "area":
                rec["kind"] = "shaft"  # an indoor area mapped on two levels: the opening an escalator or stair runs through
                connectors.append(rec)
            else:
                key = str(int(ls[0])) if ls[0] == int(ls[0]) else str(ls[0])
                lv.setdefault(key, {"floors": [], "walls": []})
                (lv[key]["walls"] if k == "wall" else lv[key]["floors"]).append({**rec, "kind": k})
        entrances = []
        for nid, t in ntags.items():
            if t.get("railway") == "subway_entrance" and near(nodes[nid], spec["entrance_m"]):
                x, z = nodes[nid]
                entrances.append({"osm": int(nid), "ref": t.get("ref", ""), "x": round(x, 2), "z": round(z, 2), "levels": levels(t.get("level")) or [0.0],
                                  "wheelchair": t.get("wheelchair", ""), "elevator": t.get("highway") == "elevator" or t.get("elevator") == "yes",
                                  "escalator": t.get("conveying", "") != "" or "escalator" in t.get("description", "").lower()})
        entrances.sort(key=lambda e: e["osm"])
        for group in [platforms, connectors, faregates, tracks, paths]:
            group.sort(key=lambda r: r["osm"])
        for v in lv.values():
            v["floors"].sort(key=lambda r: r["osm"])
            v["walls"].sort(key=lambda r: r["osm"])
        stations.append({"name": spec["name"], "osm": int(spec["outline"]), "outline": flat(outline),
                         "outlineLevels": levels(ot.get("level")), "levels": dict(sorted(lv.items(), key=lambda kv: -float(kv[0]))),
                         "platforms": platforms, "connectors": connectors, "faregates": faregates, "paths": paths,
                         "entrances": entrances, "tracks": tracks})

    doc = {"version": VERSION, "source": {"osm": OSM_URL, "sha256": OSM_SHA256, "city": "public/data/sf/sf-city.json.gz", "citySha256": CITY_SHA256},
           "frame": "sf-city.json.gz meta: x east, z south, metres, unscaled", "stations": stations}
    target = out_dir / "sf-subway.json"
    target.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    out_sha = sha256(target)
    lines = []
    for s in stations:
        fl = {k: len(v["floors"]) for k, v in s["levels"].items()}
        wl = {k: len(v["walls"]) for k, v in s["levels"].items()}
        lines.append(f"{s['name']}: floors by level {fl}, walls by level {wl}, {len(s['platforms'])} platforms, "
                     f"{len(s['connectors'])} stairs/escalators/elevators/shafts, {len(s['faregates'])} fare-gate lines, "
                     f"{len(s['entrances'])} street entrances, {len(s['tracks'])} track ways.")
    (out_dir / "sf-subway.NOTICE.txt").write_text(
        "sf-subway.json - the plan of San Francisco's underground subway stations\n\n"
        "Contains information from OpenStreetMap, which is made available here under the\n"
        "Open Database License (ODbL) 1.0: https://opendatacommons.org/licenses/odbl/1-0/\n"
        "© OpenStreetMap contributors - https://www.openstreetmap.org/copyright\n\n"
        f"Source extract: {OSM_URL}\n"
        f"Source sha256:  {OSM_SHA256}\n"
        f"City file:      public/data/sf/sf-city.json.gz (sha256 {CITY_SHA256})\n"
        f"Produced by:    scripts/world-data/build-sf-subway.py ({VERSION})\n"
        f"Output sha256:  {out_sha} (sf-subway.json)\n\n"
        "This file is a Derivative Database of OpenStreetMap: the indoor mapping (indoor=*, level),\n"
        "platforms, steps, escalators, elevators, fare barriers, subway entrances and rail ways of each\n"
        "station listed, re-projected to the city file's local metres. A station keeps its name and an\n"
        "entrance its ref; no business names are carried. Any public use must keep this attribution and\n"
        "share derivative databases under the ODbL.\n\n" + "\n".join(lines) + "\n")
    print(target.relative_to(root), out_sha)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

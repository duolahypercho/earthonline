"""Cook local SF street profile tiles. Run from the repository root.

No third party records are shipped. For offline cooking, --input-dir takes
block0.json, block5000.json, ... and open-defects.json from the URLs below.
The MTA feed supplies the primary class. Special designations are additive.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native"
BLOCK = ("https://services.sfmta.com/arcgis/rest/services/ROW/rightofway/MapServer/0/query?"
         "where=1%3D1&outFields=OBJECTID%2CCNN%2CBSP_CLASS%2CPARK%2CSTNAME%2CSTTYPE"
         "&orderByFields=OBJECTID&returnGeometry=true&outSR=4326&geometryPrecision=7"
         "&resultOffset={}&resultRecordCount=5000&f=json")
CASES = ("https://data.sfgov.org/resource/vw6y-z8j6.json?"
         "%24select=service_request_id,service_subtype,service_details,street,lat,long,requested_datetime"
         "&%24where=(service_name%3D%27Street%20Defect%27%20OR%20service_name%3D%27Sidewalk%20and%20Curb%27)"
         "%20AND%20status_description%3D%27Open%27"
         "%20AND%20requested_datetime%20%3E%3D%20%272026-01-01T00%3A00%3A00%27"
         "%20AND%20requested_datetime%20%3C%20%272026-12-15T00%3A00%3A00%27"
         "&%24order=service_request_id&%24limit=5000")
CLASSES = {"Neighborhood Residential", "Residential Throughway", "Neighborhood Commercial",
           "Alley", "Park Interior", "Commercial Throughway", "Mixed-use", "Downtown Commercial",
           "Industrial", "Downtown Residential", "Paseo"}
SUFFIX = dict(street="st", avenue="ave", boulevard="blvd", drive="dr", place="pl", lane="ln",
              court="ct", road="rd", way="way", terrace="ter", alley="aly", circle="cir",
              highway="hwy", parkway="pkwy", square="sq")
# Four by four engine tiles per input file, independent of runtime ground scale.
TILE = 4 * 128


def name(text):
    parts = (text or "").lower().replace(".", "").split()
    if parts:
        parts[-1] = SUFFIX.get(parts[-1], parts[-1])
        if parts[0].startswith("0") and len(parts[0]) > 1:
            parts[0] = parts[0].lstrip("0")
    return " ".join(parts)


def points(r):
    return list(zip(r["p"][::2], r["p"][1::2]))


def distance(p, a, b, heading=None):
    dx, dz = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dz)
    # Same heading tolerance as the pavement survey matcher. Ignore side streets.
    if not length or (heading and abs(dx*heading[0]+dz*heading[1]) <
                      math.cos(math.radians(25))*length*math.hypot(*heading)):
        return math.inf
    t = max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dz)/(length*length)))
    return math.hypot(a[0]+t*dx-p[0], a[1]+t*dz-p[1])


def special_rules(segments):
    # SF Better Streets Plan street types and map, and the bounds in
    # https://www.sfmta.com/media/22905/download#page=14
    # https://sfpublicworks.org/project/public-and-private-partnership-transforms-alley-hayes-valley-livable-public-space
    # https://sfplanning.org/sites/default/files/documents/cac/Octavia_Boulevard_Overview_MOCAC-09212015.pdf
    # Use shared survey vertices, so a split way cannot extend a treatment
    # to the next block. Market ends at the waterfront.
    named = collections.defaultdict(set)
    for r in segments:
        if r.get("n") and not r.get("sep"):
            named[r["n"]].update(points(r))

    def cross(a, b):
        return [p[0] for p in named[a] & named[b]]

    return {
        "Linden Street": ("Shared Public Way", max(cross("Linden Street", "Octavia Street")),
                          min(cross("Linden Street", "Gough Street"))),
        "Fulton Street": ("Park Edge", max(cross("Fulton Street", "La Playa Street")),
                          min(cross("Fulton Street", "Stanyan Street"))),
        "Market Street": ("Ceremonial/Civic", max(cross("Market Street", "Octavia Boulevard")), math.inf),
        "Octavia Boulevard": ("Multi-way Boulevard", -math.inf, math.inf),
        "Park Presidio Boulevard": ("Parkway", -math.inf, math.inf),
    }


def build(segments, blocks, cases, project, tags, pavement):
    lines = collections.defaultdict(list)
    for block in blocks:
        a = block["attributes"]
        if a["BSP_CLASS"] not in CLASSES:
            continue
        key = name((a["STNAME"] or "")+" "+(a["STTYPE"] or ""))
        for path in (block.get("geometry") or {}).get("paths", []):
            path = [project(*p[:2]) for p in path]
            for start, end in zip(path, path[1:]):
                lines[key].append((start, end, a["CNN"], a["BSP_CLASS"]))
    overlays = special_rules(segments)
    tiles = collections.defaultdict(dict)
    candidates = collections.defaultdict(list)
    for r in segments:
        if r.get("sep") or not r.get("k"):
            continue
        path = points(r)
        if len(path) < 2:
            continue
        record = {}
        surface = tags.get(r.get("sid"))
        if surface:
            record["surface"] = surface
        n = r.get("n", "")
        key = name(n)
        half = (r.get("w") or 0) / 2
        if key and half and r["hw"] not in {"footway", "path", "cycleway"}:
            # Longest edge gives a stable tangent even if a short connector bends.
            a, b = max(zip(path, path[1:]), key=lambda pair: math.dist(*pair))
            mid = ((a[0]+b[0])/2, (a[1]+b[1])/2)
            heading = (b[0]-a[0], b[1]-a[1])
            dist, cnn, kind = min(((distance(mid, s, e, heading), cnn, kind)
                                   for s, e, cnn, kind in lines.get(key, ())),
                                  default=(math.inf, None, None))
            if dist <= half:
                record.update(cnn=cnn, kind=kind)
                if cnn in pavement:
                    record["pci"] = pavement[cnn]
            if n in overlays:
                special, lo, hi = overlays[n]
                if all(lo <= p[0] <= hi for p in path):
                    record["special"] = special
            if "kind" in record and r["hw"] not in {"pedestrian", "living_street"}:
                walk = max(r.get("sl") or 0, r.get("sr") or 0)
                candidates[key].append((path, half, walk, record))
        if record:
            index = tuple(math.floor(v/TILE) for v in path[0])
            tiles[index][r["k"]] = record
    for c in cases:
        kind = {"collapsed_sidewalk": "settled", "lifted_sidewalk_other": "lifted",
                "lifted_sidewalk_tree_roots": "lifted"}.get(c.get("service_details"))
        if c["service_subtype"] == "pavement_defect":
            kind = "pavement"
        if not kind or not c.get("lat") or not c.get("long"):
            continue
        p = project(float(c["long"]), float(c["lat"]))
        if not all(map(math.isfinite, p)):
            continue
        nearest = None
        for path, half, walk, record in candidates.get(name(c.get("street")), ()):
            d = min(distance(p, a, b) for a, b in zip(path, path[1:]))
            if nearest is None or d < nearest[0]:
                nearest = d, half, walk, record
        if nearest:
            d, half, walk, record = nearest
            if (d <= half if kind == "pavement" else half <= d <= half+walk):
                record.setdefault("reports", []).append(dict(kind=kind, x=round(p[0], 3), z=round(p[1], 3)))
    return tiles

def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--no-sf-street-profiles-cache", action="store_true")
    args = parser.parse_args()
    inputs = {"builder": sha(Path(__file__).read_bytes())}

    def source(path):
        raw = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = sha(raw)
        return json.loads(gzip.decompress(raw))

    def feed(file, url):
        if args.input_dir:
            data = (args.input_dir/file).read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
        inputs[url] = sha(data)
        return json.loads(data)

    blocks = []
    for i in range(0, 100000, 5000):
        result = feed(f"block{i}.json", BLOCK.format(i))
        blocks.extend(result["features"])
        if not result.get("exceededTransferLimit"):
            break
        if len(result["features"]) != 5000:
            raise ValueError("incomplete SFMTA page")
    cases = feed("open-defects.json", CASES)
    if len(cases) == 5000:
        raise ValueError("truncated 311 results")
    city = source(ROOT/"public/data/sf/sf-city.json.gz")
    tags = {"sf-street-"+str(w["id"]): w["surface"] for w in city["roads"] if w.get("surface")}
    center, proj = city["meta"]["center"], city["meta"]["projection"]
    del city

    def project(lon, lat):
        return ((lon-center["lon"])*proj["metersPerDegreeLon"], (center["lat"]-lat)*proj["metersPerDegreeLat"])

    pavement = {r[0]: r[1] for r in source(ROOT/"public/data/sf/sf-pavement.json.gz")["segments"]}
    segments = source(NATIVE/"eo-street/data/street-city.json.gz")["segments"]
    cache = Path(os.environ.get("EO_NATIVE_CACHE", NATIVE/"cache"))/"sf-street-profiles"
    version = sha(json.dumps(inputs, sort_keys=True).encode())
    out = cache/version
    out.mkdir(parents=True, exist_ok=True)
    notice = out/"profiles.NOTICE.txt"
    if not notice.exists() or args.no_sf_street_profiles_cache:
        tiles = build(segments, blocks, cases, project, tags, pavement)
        counts = collections.Counter()
        outputs = {}
        for (x, z), rows in sorted(tiles.items()):
            for r in rows.values():
                counts.update([r[k] for k in ("kind", "special") if k in r])
                counts.update(d["kind"] for d in r.get("reports", []))
            path = out/f"{x}_{z}.json"
            data = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            path.with_suffix(".tmp").write_bytes(data)
            path.with_suffix(".tmp").replace(path)
            outputs[path.name] = sha(data)
        attribution = [
            "SFMTA ROW Street Centerlines. Local reference only. Redistribution terms unverified.",
            "DataSF 311 Cases (open at retrieval) and street pavement condition. PDDL 1.0.",
            "OpenStreetMap contributors, ODbL 1.0. See public/data/sf/sf-city.NOTICE.txt.",
            "SF Better Streets Plan https://sfbetterstreets.org/design-guidelines/street-types/index.html",
            "Locations are approximate. Generic reports do not establish a pothole or its dimensions.",
        ]
        if not CLASSES.issubset(counts):
            raise ValueError("incomplete primary classes")
        notice.write_text(json.dumps(dict(attribution=attribution, inputs=inputs, outputs=outputs,
                                          counts=counts, segments=sum(map(len, tiles.values()))), indent=2))
    (cache/"current.tmp").write_text(version)
    (cache/"current.tmp").replace(cache/"current")
    summary = json.loads(notice.read_text())
    print(out, len(summary["outputs"]), "cells", summary["segments"], "segments", summary["counts"])


if __name__ == "__main__":
    main()

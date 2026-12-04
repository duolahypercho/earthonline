#!/usr/bin/env python3
"""Build the 7th & Harrison underpass dressing site file from an OSM extract.

Usage:
  python3 scripts/world-data/build-underpass-site.py external/osm/SanFrancisco.osm.gz

Writes native/eo-props/data/underpass-7th-harrison.json and its NOTICE. Python
standard library only.

What it keeps (all from OpenStreetMap, ODbL):
  * the parking lots (amenity=parking ways) within SITE_RADIUS_M of the site
    centre that lie under the I-80 viaduct or its ramps (a lot edge within
    UNDER_M of a bridge=yes motorway or motorway_link way);
  * the fences (barrier=fence ways) that run along those lots: at least
    ALONG_SHARE of the fence's length within ALONG_M of a kept lot's outline
    or inside it;
  * the gates (barrier=gate nodes) on the kept fences.

Each fence records why it is drawn as chain link: OSM's own fence_type tag
where there is one, otherwise INFERRED (a lot perimeter on the freeway's
right-of-way; Mapillary imagery of 7th Street shows chain link there).
"""
import gzip
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SITE = (37.77534, -122.40564)  # SFMTA's 7th St./Harrison Lot entrance (sf-parking), lat, lon
SITE_RADIUS_M = 160.0
UNDER_M = 12.0
ALONG_M = 3.0
ALONG_SHARE = 0.6
SAMPLE_M = 1.0
# The black windscreen on the chain link along the southwest side of 7th Street (Mapillary,
# marker_geo1, 2025-08-19, looking northwest up 7th Street under the deck: the fabric on the
# left). A fence segment carries it when it runs along 7th Street (within WIND_STREET_M of its
# centreline, within WIND_ANGLE_DEG of parallel) on the street's left as one drives it (the
# one-way's direction, northwest).
WIND_STREET = "7th Street"
WIND_STREET_M = 20.0
WIND_ANGLE_DEG = 20.0
WIND_EVIDENCE = "Mapillary image by marker_geo1, 2025-08-19, 7th Street under I-80 looking northwest: black windscreen on the chain link on the southwest side (viewed, not downloaded)"

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native/eo-props/data/underpass-7th-harrison.json"
NOTICE = ROOT / "native/eo-props/data/underpass-7th-harrison.NOTICE.txt"


def local_xy(lat, lon):
    """Metres east and north of the site centre (equirectangular; the site is 0.3 km across)."""
    k = 111_320.0
    return ((lon - SITE[1]) * k * math.cos(math.radians(SITE[0])), (lat - SITE[0]) * k)


def seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / l2))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def poly_dist(p, pts):
    return min(seg_dist(p, pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def inside(p, pts):
    c = False
    for i in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def samples(pts):
    out = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        n = max(1, math.ceil(math.dist(a, b) / SAMPLE_M))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return out + [pts[-1]]


def main():
    src = Path(sys.argv[1])
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    nodes, gates, ways = {}, {}, []
    with gzip.open(src, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == "node":
                lat, lon = float(el.get("lat")), float(el.get("lon"))
                if math.hypot(*local_xy(lat, lon)) < SITE_RADIUS_M + 400.0:
                    nodes[el.get("id")] = (lat, lon)
                    tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
                    if tags.get("barrier") == "gate":
                        gates[el.get("id")] = tags
                el.clear()
            elif el.tag == "way":
                refs = [n.get("ref") for n in el.findall("nd")]
                if refs and all(r in nodes for r in refs):
                    tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
                    ways.append((int(el.get("id")), refs, tags))
                el.clear()
            elif el.tag == "relation":
                el.clear()
    xy = {k: local_xy(*v) for k, v in nodes.items()}
    near = lambda refs: any(math.hypot(*xy[r]) < SITE_RADIUS_M for r in refs)
    bridges = [[xy[r] for r in refs] for _, refs, t in ways if t.get("bridge") == "yes" and t.get("highway") in ("motorway", "motorway_link")]
    street = [[xy[r] for r in refs] for _, refs, t in ways if t.get("name") == WIND_STREET and t.get("highway") and t.get("oneway") == "yes" and near(refs)]
    lots = []
    for wid, refs, t in ways:
        if t.get("amenity") != "parking" or refs[0] != refs[-1] or not near(refs):
            continue
        pts = [xy[r] for r in refs]
        under = any(min(poly_dist(q, pts) for q in samples(b)) < UNDER_M or any(inside(q, pts) for q in samples(b)) for b in bridges)
        if under:
            lots.append((wid, pts, t))
    fences, gate_out = [], []
    for wid, refs, t in ways:
        if t.get("barrier") != "fence" or not near(refs):
            continue
        pts = [xy[r] for r in refs]
        ss = samples(pts)
        along = sum(1 for q in ss if any(poly_dist(q, lp) < ALONG_M or inside(q, lp) for _, lp, _ in lots)) / len(ss)
        if along < ALONG_SHARE:
            continue
        ft = t.get("fence_type")
        evidence = f"OSM fence_type={ft}" if ft else "INFERRED chain link: a lot perimeter on the I-80 right-of-way (Mapillary 7th Street imagery 2014-02-03, 2025-08-19 shows chain link there)"
        if ft and ft != "chain_link":
            continue
        # the fabric's outward face (away from the lot it encloses): the side of the longest
        # segment whose point 1 m off is outside every kept lot.
        i = max(range(len(pts) - 1), key=lambda k: math.dist(pts[k], pts[k + 1]))
        (ax, ay), (bx, by) = pts[i], pts[i + 1]
        L = math.dist(pts[i], pts[i + 1])
        left = ((ax + bx) / 2 - (by - ay) / L, (ay + by) / 2 + (bx - ax) / L)
        outward = "right" if any(inside(left, lp) for _, lp, _ in lots) else "left"
        wind = []
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            best = None
            for ln in street:
                for j in range(len(ln) - 1):
                    d = seg_dist(m, ln[j], ln[j + 1])
                    if best is None or d < best[0]:
                        best = (d, ln[j], ln[j + 1])
            if best is None or best[0] > WIND_STREET_M:
                continue
            d, p0, p1 = best
            sh = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            fh = math.atan2(b[1] - a[1], b[0] - a[0])
            ang = abs(math.degrees(fh - sh)) % 180
            if min(ang, 180 - ang) > WIND_ANGLE_DEG:
                continue
            # left of the street as driven (x east, y north: left is +90 degrees)
            if (p1[0] - p0[0]) * (m[1] - p0[1]) - (p1[1] - p0[1]) * (m[0] - p0[0]) <= 0:
                continue
            # which side of the fence the street is on (its left: the way's +90 degrees)
            street_left = (b[0] - a[0]) * (p0[1] - a[1]) - (b[1] - a[1]) * (p0[0] - a[0]) > 0
            wind.append({"segment": k, "streetSide": "left" if street_left else "right"})
        rec = {"osmWay": wid, "points": [[round(nodes[r][0], 7), round(nodes[r][1], 7)] for r in refs], "fenceType": "CL-6", "evidence": evidence, "alongLotShare": round(along, 2), "outward": outward}
        if wind:
            rec["windscreen"] = wind
            rec["windscreenEvidence"] = WIND_EVIDENCE
        fences.append(rec)
        for k, r in enumerate(refs):
            if r in gates:
                gate_out.append({"osmNode": int(r), "lat": round(nodes[r][0], 7), "lon": round(nodes[r][1], 7), "fenceWay": wid, "vertex": k, "tags": gates[r]})
    doc = {
        "site": "7th Street and Harrison Street under I-80, San Francisco",
        "centre": list(SITE),
        "rules": {"siteRadiusM": SITE_RADIUS_M, "lotUnderBridgeM": UNDER_M, "fenceAlongLotM": ALONG_M, "fenceAlongShare": ALONG_SHARE},
        "osm": {"file": src.name, "sha256": sha},
        "lots": [{"osmWay": wid, "tags": {k: v for k, v in t.items() if k in ("amenity", "name", "operator", "access", "parking", "surface")}} for wid, _, t in lots],
        "fences": fences,
        "gates": gate_out,
    }
    body = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    OUT.write_text(body, encoding="utf-8")
    out_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    NOTICE.write_text(
        "7th & Harrison underpass dressing site (underpass-7th-harrison.json)\n\n"
        "© OpenStreetMap contributors. ODbL 1.0, https://www.openstreetmap.org/copyright\n"
        "BBBike San Francisco extract, https://download.bbbike.org/osm/bbbike/SanFrancisco/\n"
        f"OSM source {src.name}, served 2026-11-29, SHA-256 {sha}.\n"
        f"{len(lots)} parking lots under the I-80 viaduct and its ramps, {len(fences)} fence ways\n"
        f"along them and {len(gate_out)} gates keep their OSM ids. Fence sizes are not in OSM:\n"
        "they come from the street-standards table (chain-link-fence-cl6: Caltrans 2026\n"
        "Standard Plan A85; chain-link-fabric: Daly City Section 02445). A fence without an\n"
        "OSM fence_type is INFERRED chain link (see each fence's evidence). A fence's outward\n"
        "side (its fabric's face) is the side away from the lot it runs along (OSM geometry).\n"
        "The windscreen segments run along 7th Street on its southwest side, where Mapillary\n"
        "imagery (marker_geo1, 2025-08-19, CC BY-SA 4.0, viewed, not copied) shows black\n"
        "windscreen on the chain link; only that observation, no image, is used.\n"
        "Derived with scripts/world-data/build-underpass-site.py.\n"
        f"Output SHA-256 {out_sha}\n",
        encoding="utf-8",
    )
    print(f"{len(lots)} lots, {len(fences)} fences, {len(gate_out)} gates -> {OUT.relative_to(ROOT)}")
    for fe in fences:
        print(" fence", fe["osmWay"], len(fe["points"]), "pts", fe["evidence"][:40], fe["alongLotShare"], "outward", fe["outward"], "windscreen", fe.get("windscreen", []))
    for g in gate_out:
        print(" gate", g["osmNode"], "on", g["fenceWay"], g["tags"])


if __name__ == "__main__":
    main()

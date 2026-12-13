#!/usr/bin/env python3
"""Build the building record (plan step BU2): one row per runtime building.

Joins, per runtime footprint (the OpenStreetMap extract `sf-city.json`
detailBuildings, the DataSF footprint pack `sf-footprints.json` and the
supplement `sf-footprint-supplement.json`):

- the footprint itself (area, vertex count, which file it came from);
- the lidar height and roof statistics of DataSF "Building Footprints"
  (ynuv-fyni, PDDL 1.0): every DataSF footprint whose centroid falls inside the
  runtime footprint is joined to it, and its median height above ground, its
  highest return, its spread and its ground are combined by area;
- the assessor roll and land-use fields already joined per building in
  `building-metadata/v1` and `v1-pack` (assessor class and use code, storeys,
  year built, residential units) and the supplement's own civic fields;
- ground-floor use and street frontage from the same metadata tiles;
- the tagged OpenStreetMap height and levels, for comparison.

Every field carries a confidence class with a rule written below (no number
is guessed): lidar `one` (one DataSF footprint, area ratio 0.8..1.25), `many`
(several, together covering 0.8..1.25 of the area), `part` (covering 0.3..0.8),
`weak` (under 0.3 or over 1.25), `none`; assessor `joined` (the metadata names
the assessor roll among its sources), `landuse` (land-use table only), `none`.

Where the metadata tiles carry no assessor join (most DataSF pack footprints),
the 2025 closed assessor roll (wv5m-vpq2, PDDL 1.0) is joined directly through
the footprint's parcel key (`mblr`: "SF" + block + lot, building letter
dropped when the exact key is absent).

Usage:
  build-sf-building-record.py <datasf-pages-dir> <roll-pages-dir> <out.json.gz> <coverage.json>

<datasf-pages-dir> holds the JSON pages fetched from
https://data.sf.gov/resource/ynuv-fyni.json ($select of the lidar fields and
`shape`, ordered by sf16_bldgid, 50000 a page).
"""
import glob
import gzip
import hashlib
import json
import math
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SF = os.path.join(REPO, "public", "data", "sf")
GRID = 25.0


def load_gz(path):
    with gzip.open(path) as f:
        return json.load(f)


def ring_area_centroid(ring):
    a = cx = cz = 0.0
    n = len(ring)
    for i in range(n):
        x0, z0 = ring[i]
        x1, z1 = ring[(i + 1) % n]
        c = x0 * z1 - x1 * z0
        a += c
        cx += (x0 + x1) * c
        cz += (z0 + z1) * c
    if abs(a) < 1e-9:
        xs = [p[0] for p in ring]
        zs = [p[1] for p in ring]
        return 0.0, (sum(xs) / n, sum(zs) / n)
    return abs(a) / 2.0, (cx / (3.0 * a), cz / (3.0 * a))


def inside(ring, x, z):
    c = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, zi = ring[i]
        xj, zj = ring[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            c = not c
        j = i
    return c


def flat_ring(points):
    r = [(points[i], points[i + 1]) for i in range(0, len(points) - 1, 2)]
    if len(r) > 1 and r[0] == r[-1]:
        r.pop()
    return r


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def weighted_median(pairs):
    pairs = sorted(p for p in pairs if p[0] is not None and p[1] > 0)
    if not pairs:
        return None
    total = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2.0:
            return v
    return pairs[-1][0]


def main():
    pages_dir, roll_dir, out_path, cov_path = sys.argv[1:5]
    roll = {}
    roll_sha = {}
    for rf in sorted(glob.glob(os.path.join(roll_dir, "roll*.json"))):
        with open(rf, "rb") as f:
            raw = f.read()
        roll_sha[os.path.basename(rf)] = hashlib.sha256(raw).hexdigest()
        for row in json.loads(raw):
            roll[row["parcel_number"]] = row

    def parcel_of(mblr):
        if not mblr or not mblr.startswith("SF"):
            return None
        k = mblr[2:]
        for c in (k, k[:-1], k[:7]):
            if c in roll:
                return c
        return None
    city = load_gz(os.path.join(SF, "sf-city.json.gz"))
    proj = city["meta"]["projection"]
    lat0 = city["meta"]["center"]["lat"]
    lon0 = city["meta"]["center"]["lon"]
    mlat = proj["metersPerDegreeLat"]
    mlon = proj["metersPerDegreeLon"]

    def plan(lon, lat):
        return ((lon - lon0) * mlon, (lat0 - lat) * mlat)

    # --- runtime footprints -------------------------------------------------
    runtime = []
    for b in city["detailBuildings"]:
        runtime.append(("extract", b))
    pack = load_gz(os.path.join(SF, "sf-footprints.json.gz"))
    for b in pack["detailBuildings"]:
        runtime.append(("pack", b))
    with open(os.path.join(SF, "sf-footprint-supplement.json")) as f:
        supp = json.load(f)
    for b in supp["buildings"]:
        runtime.append(("supplement", b))

    recs = []
    grid = {}
    for src, b in runtime:
        ring = flat_ring(b["points"])
        if len(ring) < 3:
            continue
        area, cen = ring_area_centroid(ring)
        xs = [p[0] for p in ring]
        zs = [p[1] for p in ring]
        r = {
            "id": str(b["id"]),
            "src": src,
            "ring": ring,
            "area": area,
            "bbox": (min(xs), min(zs), max(xs), max(zs)),
            "osm_h": fnum(b.get("height")),
            "osm_levels": fnum(b.get("levels")),
            "members": [],
            "civic": b.get("civic"),
        }
        k = len(recs)
        recs.append(r)
        for gx in range(int(math.floor(r["bbox"][0] / GRID)), int(math.floor(r["bbox"][2] / GRID)) + 1):
            for gz in range(int(math.floor(r["bbox"][1] / GRID)), int(math.floor(r["bbox"][3] / GRID)) + 1):
                grid.setdefault((gx, gz), []).append(k)

    # --- decks over footprints -----------------------------------------------
    # A bridge way of the extract whose deck (its lanes at the state highway
    # lane width, Caltrans HDM Index 301.1, from the standards table) passes
    # over a footprint: the survey's first returns there are partly the deck,
    # so its lidar heights are kept but marked `overhead`.
    with open(os.path.join(REPO, "scripts", "world-data", "sources", "california-street-standards.json")) as f:
        std = json.load(f)
    lane_w = None
    stack = [std]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if o.get("id") == "travel-lane-width-state-highway-min":
                lane_w = float(o["metricValue"])
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    assert lane_w, "standards: travel-lane-width-state-highway-min"
    overhead = set()
    for road in city["roads"]:
        if not road.get("bridge"):
            continue
        half = max(1, int(road.get("lanes") or 1)) * lane_w / 2.0
        pts = road["points"]
        for i in range(0, len(pts) - 3, 2):
            x0, z0, x1, z1 = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
            seg = math.hypot(x1 - x0, z1 - z0)
            steps = max(1, int(seg / 2.0))
            for s_ in range(steps + 1):
                x = x0 + (x1 - x0) * s_ / steps
                z = z0 + (z1 - z0) * s_ / steps
                for k in grid.get((int(math.floor(x / GRID)), int(math.floor(z / GRID))), []):
                    if k in overhead:
                        continue
                    r = recs[k]
                    bb = r["bbox"]
                    if bb[0] - half <= x <= bb[2] + half and bb[1] - half <= z <= bb[3] + half:
                        if inside(r["ring"], x, z) or any(math.hypot(px - x, pz - z) <= half for px, pz in r["ring"]):
                            overhead.add(k)

    # --- DataSF lidar footprints --------------------------------------------
    page_files = sorted(glob.glob(os.path.join(pages_dir, "page-*.json")))
    page_sha = {}
    ds_rows = 0
    ds_joined = 0
    ds_lidar = 0
    for pf in page_files:
        with open(pf, "rb") as f:
            raw = f.read()
        page_sha[os.path.basename(pf)] = hashlib.sha256(raw).hexdigest()
        for row in json.loads(raw):
            ds_rows += 1
            shp = row.get("shape")
            if not shp:
                continue
            polys = shp["coordinates"] if shp["type"] == "MultiPolygon" else [shp["coordinates"]]
            best = None
            for poly in polys:
                ring = [plan(c[0], c[1]) for c in poly[0]]
                if len(ring) > 1 and ring[0] == ring[-1]:
                    ring.pop()
                if len(ring) < 3:
                    continue
                a, c = ring_area_centroid(ring)
                if best is None or a > best[0]:
                    best = (a, c)
            if best is None:
                continue
            a, (cx, cz) = best
            med = fnum(row.get("hgt_median_m"))
            mx = fnum(row.get("hgt_maxcm"))
            sd = fnum(row.get("hgt_stdcm"))
            cells = fnum(row.get("hgt_cells50cm")) or 0.0
            gnd = fnum(row.get("gnd_min_m"))
            if med is not None and cells > 0:
                ds_lidar += 1
            cands = grid.get((int(math.floor(cx / GRID)), int(math.floor(cz / GRID))), [])
            hit = None
            for k in cands:
                r = recs[k]
                bb = r["bbox"]
                if bb[0] <= cx <= bb[2] and bb[1] <= cz <= bb[3] and inside(r["ring"], cx, cz):
                    if hit is None or r["area"] < recs[hit]["area"]:
                        hit = k
            if hit is None:
                continue
            ds_joined += 1
            recs[hit]["members"].append({
                "area": a,
                "med": med if cells > 0 else None,
                "max": mx / 100.0 if (mx is not None and cells > 0) else None,
                "sd": sd / 100.0 if (sd is not None and cells > 0) else None,
                "gnd": gnd,
                "mblr": row.get("mblr"),
                "asof": row.get("data_as_of"),
            })

    # --- metadata tiles (assessor roll, land use, ground floor) -------------
    meta = {}
    for sub in ("v1", "v1-pack"):
        for tf in glob.glob(os.path.join(SF, "building-metadata", sub, "tile_*.json")):
            with open(tf) as f:
                d = json.load(f)
            meta.update(d["buildings"])

    # --- the record -----------------------------------------------------------
    out = {}
    cov = {
        "records": 0,
        "by_source": {},
        "lidar": {"one": 0, "many": 0, "part": 0, "weak": 0, "none": 0},
        "assessor": {"joined": 0, "roll": 0, "roll-many": 0, "landuse": 0, "none": 0},
        "roll_year_1900": 0,
        "lidar_overhead": 0,
        "storeys": 0,
        "year": 0,
        "use": 0,
        "frontage": 0,
        "ground_floor_units": 0,
        "osm_height_tagged": 0,
        "osm_height_tagged_extract": 0,
        "extract_records": 0,
        "extract_with_lidar_one_or_many": 0,
        "extract_untagged_with_lidar": 0,
    }
    for ki, r in enumerate(recs):
        cov["records"] += 1
        cov["by_source"][r["src"]] = cov["by_source"].get(r["src"], 0) + 1
        mem = r["members"]
        lid = [m for m in mem if m["med"] is not None]
        cover = sum(m["area"] for m in lid) / r["area"] if r["area"] > 0 else 0.0
        if not lid:
            lc = "none"
        elif len(lid) == 1 and 0.8 <= cover <= 1.25:
            lc = "one"
        elif 0.8 <= cover <= 1.25:
            lc = "many"
        elif 0.3 <= cover < 0.8:
            lc = "part"
        else:
            lc = "weak"
        cov["lidar"][lc] += 1
        lidar = None
        if lid:
            med = weighted_median([(m["med"], m["area"]) for m in lid])
            mx = max((m["max"] for m in lid if m["max"] is not None), default=None)
            # pooled spread: each member's own spread and its median's distance from the whole's
            sdm = [m for m in lid if m["sd"] is not None]
            sd = math.sqrt(sum(m["area"] * (m["sd"] ** 2 + (m["med"] - med) ** 2) for m in sdm) / sum(m["area"] for m in sdm)) if sdm else None
            gnd = min((m["gnd"] for m in lid if m["gnd"] is not None), default=None)
            lidar = {
                "conf": lc,
                "cover": round(cover, 3),
                "n": len(lid),
                "medianM": round(med, 2),
                "maxM": round(mx, 2) if mx is not None else None,
                "sdM": round(sd, 2) if sd is not None else None,
                "groundM": round(gnd, 2) if gnd is not None else None,
                "asOf": lid[0]["asof"],
                "overhead": ki in overhead,
            }
            if ki in overhead:
                cov["lidar_overhead"] += 1
        md = meta.get(r["id"])
        civic = r["civic"] or {}
        srcs = (md or {}).get("sources", [])
        # the roll through the joined footprints' parcels (largest member first)
        parcels = []
        for m in sorted(mem, key=lambda m: -m["area"]):
            pc = parcel_of(m["mblr"])
            if pc and pc not in parcels:
                parcels.append(pc)
        rr = roll.get(parcels[0]) if parcels else None
        if any(s.startswith("assessor") for s in srcs) or civic.get("storeys") is not None:
            ac = "joined"
        elif rr is not None:
            ac = "roll" if len(parcels) == 1 else "roll-many"
        elif md and any(s.startswith("planning-land-use") for s in srcs):
            ac = "landuse"
        else:
            ac = "none"
        cov["assessor"][ac] += 1
        ev = (md or {}).get("evidence", {})
        storeys = (md or {}).get("storeys") if ac == "joined" else None
        if storeys is None:
            storeys = civic.get("storeys")
        year = (md or {}).get("yearBuilt") or civic.get("yearBuilt")
        roll_class = roll_use = roll_units = None
        if rr is not None:
            rs = fnum(rr.get("number_of_stories"))
            ry = fnum(rr.get("year_property_built"))
            if storeys is None and rs and rs > 0:
                storeys = int(round(rs))
            if not year and ry and ry > 0:
                year = int(ry)
            roll_class = rr.get("property_class_code")
            roll_use = rr.get("use_code")
            ru = fnum(rr.get("number_of_units"))
            roll_units = int(ru) if ru and ru > 0 else None
            if ry == 1900:
                cov["roll_year_1900"] += 1
        gf = (md or {}).get("groundFloor") or {}
        rec = {
            "src": r["src"],
            "areaM2": round(r["area"], 1),
            "osm": {"heightM": r["osm_h"], "levels": r["osm_levels"]},
            "lidar": lidar,
            "assessor": {
                "conf": ac,
                "class": ev.get("assessorClass") or civic.get("propertyClass") or roll_class,
                "useCode": ev.get("assessorUse") or civic.get("useCode") or roll_use,
                "storeys": storeys,
                "yearBuilt": year,
                "units": (md or {}).get("residentialUnits") or roll_units,
                "parcels": parcels[:4],
            },
            "use": {"use": (md or {}).get("use"), "subtype": (md or {}).get("subtype"), "conf": (md or {}).get("confidence")},
            "ground": {"frontageM": gf.get("frontageM"), "units": len(gf.get("units") or []), "lobby": gf.get("lobby")},
        }
        if storeys:
            cov["storeys"] += 1
        if year:
            cov["year"] += 1
        if rec["use"]["use"]:
            cov["use"] += 1
        if gf.get("frontageM") is not None:
            cov["frontage"] += 1
        if gf.get("units"):
            cov["ground_floor_units"] += 1
        if r["osm_h"] and r["osm_h"] > 0:
            cov["osm_height_tagged"] += 1
        if r["src"] == "extract":
            cov["extract_records"] += 1
            if r["osm_h"] and r["osm_h"] > 0:
                cov["osm_height_tagged_extract"] += 1
            if lc in ("one", "many"):
                cov["extract_with_lidar_one_or_many"] += 1
                if not (r["osm_h"] and r["osm_h"] > 0):
                    cov["extract_untagged_with_lidar"] += 1
        out[r["id"]] = rec

    cov["datasf_rows"] = ds_rows
    cov["datasf_rows_with_lidar"] = ds_lidar
    cov["datasf_rows_joined"] = ds_joined
    doc = {
        "meta": {
            "version": "sf-building-record-v1",
            "frame": city["meta"]["projection"]["axes"],
            "step": "BU2 (Docs/EARTH-ENGINE-PLAN.md 5.5)",
            "generator": "scripts/world-data/build-sf-building-record.py",
            "sources": [
                {"name": "DataSF Building Footprints (ynuv-fyni)", "license": "PDDL 1.0",
                 "url": "https://data.sf.gov/resource/ynuv-fyni.json", "pages": page_sha},
                {"name": "DataSF Assessor Historical Secured Property Tax Rolls (wv5m-vpq2), closed roll 2025", "license": "PDDL 1.0",
                 "url": "https://data.sf.gov/resource/wv5m-vpq2.json", "pages": roll_sha},
                {"name": "building-metadata/v1 and v1-pack (assessor roll wv5m-vpq2, land use c5ge-t6pj, as joined there)", "license": "PDDL 1.0"},
                {"name": "sf-city.json, sf-footprints.json, sf-footprint-supplement.json (runtime footprints)"},
            ],
            "confidence": {
                "lidar": "one: one DataSF footprint whose centroid is inside, area ratio 0.8..1.25; many: several, together 0.8..1.25; part: 0.3..0.8; weak: under 0.3 or over 1.25; none: no lidar footprint joined; overhead: a mapped bridge deck (its lanes at the standards' state highway lane width) passes over the footprint, so the first returns are partly the deck",
                "assessor": "joined: the metadata names the assessor roll among its sources (or the supplement carries assessor storeys); roll: the 2025 roll through the one parcel of the joined lidar footprints; roll-many: those footprints span several parcels (the largest one's row); landuse: land-use table only; none",
            },
            "coverage": cov,
        },
        "records": out,
    }
    # mtime 0: the same inputs give the same bytes (the digest in the NOTICE holds)
    with open(out_path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(json.dumps(doc, separators=(",", ":"), sort_keys=True).encode())
    with open(cov_path, "w") as f:
        json.dump(cov, f, indent=1, sort_keys=True)
    print(json.dumps(cov, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

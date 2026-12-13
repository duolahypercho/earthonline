#!/usr/bin/env python3
"""Fetch the citywide DataSF tables the frontage survey reads.

Every set is a public DataSF (Socrata) dataset read through its SODA API
(`https://data.sf.gov/resource/<id>`), only the columns the survey uses, paged
in key order so the result does not depend on the server's row order:

    parcels-citywide        Parcels - Active and Retired (acdm-wktn), active rows,
                            GeoJSON: recorded parcel geography, SF Public Works
                            basemap, Assessor block and lot. PDDL 1.0.
    footprint-attrs         Building Footprints (ynuv-fyni) attribute columns, CSV,
                            no geometry: the 2010 lidar ground and height fields
                            per footprint and its map block-lot (`mblr`). PDDL 1.0.
    historic-districts      Historic Districts (63x5-g3m4), GeoJSON: Article 10/11,
                            California and National Register districts, their
                            documents and periods. Public Domain U.S. Government.
    analysis-neighborhoods  Analysis Neighborhoods (j2bu-swwd, the table behind the
                            map view p5b7-5n3h), GeoJSON. PDDL 1.0.

Each set's design estimate (investigation `frontage-design-v2.md` 12.1, rows
1c-1e) is recorded below; `--dry-run` counts the rows, sizes one page and
prints the estimate it makes, and a run whose estimate is more than twice
the design's stops before writing anything (the owner's rule for these
downloads, 2026-12-09).

    python3 -I native/tools/fetch-datasf.py --set parcels-citywide --dry-run
    python3 -I native/tools/fetch-datasf.py --set parcels-citywide

`--root` defaults to `<repo>/external` (git-ignored). Writes
`<root>/<folder>/<file>` and `<root>/<folder>/manifest.json` (the dataset, the
queries and their URLs, the licence, the fetch time, the row count, the bytes
and SHA-256 of the file written).
"""
import argparse, datetime, hashlib, json, os, sys, time, urllib.error, urllib.parse, urllib.request

HOST = "https://data.sf.gov/resource"
AGENT = "datasf-table-client/1.0"
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PAGE = 50000

PDDL = "Open Data Commons Public Domain Dedication and License (PDDL 1.0), http://opendatacommons.org/licenses/pddl/1.0/"
SETS = {
    "parcels-citywide": {
        "id": "acdm-wktn", "format": "geojson", "folder": "parcels/citywide", "file": "parcels.geojson",
        "select": "blklot,mapblklot,block_num,lot_num,from_address_num,to_address_num,street_name,street_type,zoning_code,active,shape",
        "where": "active = true", "order": "blklot",
        "title": "Parcels - Active and Retired (acdm-wktn): recorded parcel geography, SF Public Works basemap, Assessor block and lot",
        "license": PDDL, "estimate_mb": 100.0,
    },
    "footprint-attrs": {
        "id": "ynuv-fyni", "format": "csv", "folder": "footprints", "file": "ynuv-fyni-attrs.csv",
        "select": "sf16_bldgid,mblr,gnd_mincm,gnd_maxcm,gnd_rangecm,gnd_meancm,gnd_mediancm,hgt_mediancm,median_1st_m,peak_1st_m",
        "where": None, "order": "sf16_bldgid",
        "title": "Building Footprints (ynuv-fyni): attribute columns (2010 lidar ground and height fields, map block-lot)",
        "license": PDDL, "estimate_mb": 25.0,
    },
    "historic-districts": {
        "id": "63x5-g3m4", "format": "geojson", "folder": "areas/historic-districts", "file": "historic-districts.geojson",
        "select": None, "where": None, "order": ":id",
        "title": "Historic Districts (63x5-g3m4): Article 10 and 11, California and National Register historic districts",
        "license": "Public Domain U.S. Government (dataset metadata licenseId USGOV_WORKS)", "estimate_mb": 3.0,
    },
    "analysis-neighborhoods": {
        "id": "j2bu-swwd", "format": "geojson", "folder": "areas/analysis-neighborhoods", "file": "analysis-neighborhoods.geojson",
        "select": None, "where": None, "order": ":id",
        "title": "Analysis Neighborhoods (j2bu-swwd; the map view p5b7-5n3h draws it)",
        "license": PDDL, "estimate_mb": 1.0,
    },
}


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 429) or k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(3.0 * (k + 1))


def query(s, fmt, **extra):
    q = {}
    if s["select"]:
        q["$select"] = s["select"]
    if s["where"]:
        q["$where"] = s["where"]
    q.update(extra)
    return f"{HOST}/{s['id']}.{fmt}?" + urllib.parse.urlencode(q)


def count(s):
    q = {"$select": "count(*)"}
    if s["where"]:
        q["$where"] = s["where"]
    return int(json.loads(get(f"{HOST}/{s['id']}.json?" + urllib.parse.urlencode(q)))[0]["count"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(REPO, "external"))
    ap.add_argument("--set", action="append", default=[], choices=sorted(SETS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.set:
        sys.exit("name a --set")
    for name in a.set:
        s = SETS[name]
        rows = count(s)
        sample_n = min(rows, 2000)
        sample = get(query(s, s["format"], **{"$order": s["order"], "$limit": str(sample_n)}))
        est_mb = len(sample) / max(1, sample_n) * rows / 1e6
        print(f"{name}: {rows:,} rows; about {est_mb:.1f} MB (from {sample_n} rows); design estimate {s['estimate_mb']} MB")
        if est_mb > 2.0 * s["estimate_mb"]:
            sys.exit(f"{name}: the estimate is more than twice the design's; stopping (nothing written)")
        if a.dry_run:
            continue

        urls, feats, csv_head, csv_rows = [], [], None, []
        for off in range(0, rows, PAGE):
            url = query(s, s["format"], **{"$order": s["order"], "$limit": str(PAGE), "$offset": str(off)})
            urls.append(url)
            data = get(url)
            if s["format"] == "geojson":
                feats.extend(json.loads(data)["features"])
            else:
                lines = data.decode("utf-8").splitlines()
                if csv_head is None:
                    csv_head = lines[0]
                elif lines[0] != csv_head:
                    sys.exit(f"{name}: page at {off} has another header")
                csv_rows.extend(lines[1:])
            print(f"  {min(off + PAGE, rows):,}/{rows:,}")
        if s["format"] == "geojson":
            body = json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")).encode()
            got = len(feats)
        else:
            body = ("\n".join([csv_head] + csv_rows) + "\n").encode()
            got = len(csv_rows)
        if got != rows:
            sys.exit(f"{name}: {got} rows read, {rows} counted; nothing written")
        out = os.path.join(a.root, s["folder"])
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, s["file"])
        with open(p + ".part", "wb") as f:
            f.write(body)
        os.replace(p + ".part", p)
        manifest = {
            "source": f"DataSF, {s['title']}",
            "dataset": f"https://data.sfgov.org/d/{s['id']}",
            "license": s["license"],
            "attribution": "City and County of San Francisco (DataSF)",
            "generator": "native/tools/fetch-datasf.py",
            "fetched": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
            "query": {"$select": s["select"], "$where": s["where"], "$order": s["order"], "page": PAGE},
            "urls": urls,
            "files": [{"file": s["file"], "rows": got, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}],
        }
        with open(os.path.join(out, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        print(f"  wrote {p}: {got:,} rows, {len(body) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

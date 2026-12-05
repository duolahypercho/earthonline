"""Bake the city's parking supply: on-street spaces, city garages and lots,
meters, kerb regulations and blue zones.

Sources (DataSF, all PDDL 1.0):
  * On-Street Parking Census (9ivs-nf5y), SFMTA: publicly available on-street
    spaces per street segment (CNN), counted in the field 2008-2014 at 17 ft a
    space where the kerb is not marked.
  * SFMTA Managed Off-street Parking (vqzx-t7c4): the city's garages and lots,
    with capacity, entry and exit lanes and the main entrance.
  * Parking Meters (8vzz-qzz9), SFMTA: every metered space, on the street and
    in the city's lots, with its cap colour and the lot it belongs to.
  * Parking regulations (except non-metered color curb) (hi6h-neyh), SFMTA:
    one line per regulated stretch of kerb, with its rule, hours, time limit
    and residential permit areas.
  * Blue Curb Spaces (g69s-9jxr), SFMTA: accessible (blue zone) spaces.

Writes public/data/sf/sf-parking.json.gz and its NOTICE, positions in the city
file's local metre frame (sf-city.json.gz `meta`: x east, z south).

  python3 scripts/world-data/build-sf-parking.py [--raw DIR] [--fetch-only]

`--raw DIR` keeps the downloads (and reuses them when present); the default
place for them is the git-ignored external/parking/datasf.
"""
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

VERSION = "sf-parking-v1"
root = Path(__file__).resolve().parents[2]
out_dir = root / "public/data/sf"
portal = "https://data.sf.gov"
SETS = {
    "census": ("9ivs-nf5y", {"$select": "objectid,cnn,prkg_sply,year,collectn,shape", "$order": "objectid", "$limit": "50000"}),
    "facilities": ("vqzx-t7c4", {"$order": "objectid", "$limit": "1000"}),
    "meters": ("8vzz-qzz9", {"$select": "objectid,on_offstreet_type,osp_id,active_meter_flag,cap_color,meter_type,orientation,street_seg_ctrln_id,longitude,latitude", "$order": "objectid", "$limit": "50000"}),
    "regulations": ("hi6h-neyh", {"$select": "objectid,regulation,days,hrs_begin,hrs_end,hrlimit,rpparea1,rpparea2,rpparea3,exceptions,shape", "$order": "objectid", "$limit": "50000"}),
    "blue": ("g69s-9jxr", {"$select": "objectid,cnn,stside,spacelength,status_code,sign_category,shape", "$order": "objectid", "$limit": "50000"}),
}
raw_dir = Path(sys.argv[sys.argv.index("--raw") + 1]) if "--raw" in sys.argv else root / "external/parking/datasf"
raw_dir.mkdir(parents=True, exist_ok=True)


def fetch(name, url):
    p = raw_dir / name
    if p.exists():
        return p.read_bytes()
    body = urlopen(Request(url, headers={"User-Agent": "earth-online-data-build/1.0"}), timeout=300).read()
    p.write_bytes(body)
    return body


urls, raw, meta = {}, {}, {}
for key, (dataset, q) in SETS.items():
    urls[key] = f"{portal}/resource/{dataset}.json?" + urlencode(q)
    raw[key] = fetch(f"{key}.json", urls[key])
    m = json.loads(fetch(f"{key}-meta.json", f"{portal}/api/views/{dataset}"))
    lic = (m.get("license") or {}).get("name", "")
    assert "Public Domain Dedication" in lic, f"{dataset}: licence changed: {lic!r}; review before shipping"
    rows = json.loads(raw[key])
    assert isinstance(rows, list), f"{dataset}: not a row list: {str(rows)[:200]}"
    assert len(rows) < int(q["$limit"]), f"{dataset}: {len(rows)} rows hit the query limit"
    meta[key] = (dataset, m.get("name"), dt.datetime.fromtimestamp(m["rowsUpdatedAt"], dt.timezone.utc).strftime("%Y-%m-%d") if m.get("rowsUpdatedAt") else None)
    print(f"{key}: {dataset} {len(rows)} rows, {len(raw[key])} bytes, rows updated {meta[key][2]}")
if "--fetch-only" in sys.argv:
    sys.exit(0)

city = json.load(gzip.open(root / "public/data/sf/sf-city.json.gz"))["meta"]
c_lat, c_lon = city["center"]["lat"], city["center"]["lon"]
m_lat = city["projection"]["metersPerDegreeLat"]
m_lon = city["projection"]["metersPerDegreeLon"]


def local(lon, lat):
    return [round((lon - c_lon) * m_lon, 2), round((c_lat - lat) * m_lat, 2)]


def flat_line(shape):
    coords = (shape or {}).get("coordinates")
    if not coords:
        return []
    if shape.get("type") == "MultiLineString":
        coords = [p for part in coords for p in part]
    return [v for lon, lat in coords for v in local(lon, lat)]


def num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


rows = {k: json.loads(v) for k, v in raw.items()}
skipped = {}

# On-street census: spaces per street segment (CNN); 0 is a segment with no public parking.
census = []
for r in rows["census"]:
    line, spaces = flat_line(r.get("shape")), num(r.get("prkg_sply"))
    if len(line) < 4 or spaces is None or spaces >= 5555:  # 5555: the count sits on the other side of a divided street
        skipped["census"] = skipped.get("census", 0) + 1
        continue
    census.append([int(num(r.get("cnn"), 0)), int(spaces), int(num(r.get("year"), 0)), 1 if r.get("collectn") == "FIELD" else 0, line])

# City garages and lots: position from the facility point, else the main entrance, else none (kept for the record).
facilities = []
for r in rows["facilities"]:
    pt = (r.get("shape") or {}).get("coordinates")
    if not pt and num(r.get("main_entrance_long")) is not None and num(r.get("main_entrance_lat")) is not None:
        pt = [num(r["main_entrance_long"]), num(r["main_entrance_lat"])]
    entrance = None
    if num(r.get("main_entrance_long")) is not None and num(r.get("main_entrance_lat")) is not None:
        entrance = local(num(r["main_entrance_long"]), num(r["main_entrance_lat"]))
    facilities.append({
        "name": (r.get("facility_name") or "").strip(),
        "kind": {"G": "garage", "L": "lot"}.get(r.get("facility_type"), "unknown"),
        "owner": (r.get("owner") or "").strip().upper(),
        "capacity": int(num(r.get("capacity"), 0)),
        "entryLanes": int(num(r.get("veh_entry_lanes"), 0)),
        "exitLanes": int(num(r.get("veh_exit_lanes"), 0)),
        "at": local(pt[0], pt[1]) if pt else None,
        "entrance": entrance,
    })

# Meters: cap colour (the space's use), status, on or off street, single or multi-space.
USES = ["grey", "yellow", "black", "green", "red", "blue", "purple", "brown", "white"]
STATES = ["M", "T", "P", "L", "U"]
meters = []
for r in rows["meters"]:
    lon, lat = num(r.get("longitude")), num(r.get("latitude"))
    state = r.get("active_meter_flag") or ""
    if lon is None or lat is None or state not in STATES:
        skipped["meters"] = skipped.get("meters", 0) + 1
        continue
    colour = (r.get("cap_color") or "").strip().lower()
    meters.append(local(lon, lat) + [USES.index(colour) if colour in USES else -1, STATES.index(state), 1 if r.get("on_offstreet_type") == "OFF" else 0, 1 if r.get("meter_type") == "MS" else 0])

# Regulations: the rule, whether a car may park, time limit, days, hours, permit areas and who is exempt.
KINDS = {
    "time limited": (1, "time-limited"), "pay or permit": (1, "pay-or-permit"), "paid + permit": (1, "paid-and-permit"),
    "government permit": (1, "government-permit"), "no overnight parking": (1, "no-overnight"), "no oversized vehicles": (1, "no-oversized"),
    "limited no parking": (0, "limited-no-parking"), "no parking any time": (0, "no-parking"), "no parking anytime": (0, "no-parking"), "no stopping": (0, "no-stopping"),
}
KIND_NAMES = sorted({k for _, k in KINDS.values()})


def exempt(text):
    t = (text or "").lower()
    if "rpp holders" in t:
        return "permit-holders"
    if "passenger vehicles" in t:
        return "passenger-vehicles"
    if t.startswith("none") or t == "no":
        return "none"
    return "other" if t.strip() else ""


EXEMPT = ["", "none", "permit-holders", "passenger-vehicles", "other"]
regulations = []
for r in rows["regulations"]:
    kind = KINDS.get((r.get("regulation") or "").strip().lower())
    line = flat_line(r.get("shape"))
    if kind is None or len(line) < 4:
        skipped["regulations"] = skipped.get("regulations", 0) + 1
        continue
    rpp = "".join(sorted({(r.get(f"rpparea{i}") or "").strip().upper() for i in (1, 2, 3)} - {""}))
    regulations.append([kind[0], KIND_NAMES.index(kind[1]), num(r.get("hrlimit"), 0.0), (r.get("days") or "").strip().upper(),
                        int(num(r.get("hrs_begin"), -1)), int(num(r.get("hrs_end"), -1)), rpp, EXEMPT.index(exempt(r.get("exceptions"))), line])

# Blue zones: one point per sign of an accessible space; retired (RETD) and removed (D) signs left out.
STATUS = ["IS", "PI", ""]
blue = []
for r in rows["blue"]:
    pt = (r.get("shape") or {}).get("coordinates")
    status = {"In Service": "IS"}.get(r.get("status_code") or "", r.get("status_code") or "")
    if not pt or status in ("RETD", "D") or status not in STATUS:
        skipped["blue"] = skipped.get("blue", 0) + 1
        continue
    blue.append(local(pt[0], pt[1]) + [int(num(r.get("cnn"), 0)), STATUS.index(status), num(r.get("spacelength"), 0.0)])

doc = {
    "version": VERSION,
    "asOf": {k: v[2] for k, v in meta.items()},
    "census": census,
    "facilities": facilities,
    "meters": meters,
    "regulations": regulations,
    "blue": blue,
    "fields": {
        "census": ["cnn", "spaces", "year counted", "1 field survey / 0 from imagery", "line (flat x z)"],
        "facilities": "objects: name, kind garage|lot, owner, capacity, entry and exit lanes, at [x, z] (null: the source has no position), entrance [x, z] or null",
        "meters": ["x", "z", "use (index into meterUses; -1 unknown)", "state (index into meterStates)", "1 off-street (a city lot)", "1 multi-space pay station"],
        "meterUses": ["general", "commercial loading", "motorcycle", "short term", "six-wheel commercial loading", "accessible", "boat trailer", "tour bus", "passenger loading"],
        "meterStates": ["active", "temporarily inactive", "pay-by-plate station", "legislated, not yet installed", "unmetered"],
        "regulations": ["1 a car may park / 0 not", "kind (index into regulationKinds)", "hour limit (0 none)", "days", "from (hhmm, -1 none)", "to (hhmm, -1 none)", "permit areas (letters)", "exempt (index into regulationExempt)", "line (flat x z)"],
        "regulationKinds": KIND_NAMES,
        "regulationExempt": EXEMPT,
        "blue": ["x", "z", "cnn", "sign status (index into blueStatus)", "space length ft (0 unknown)"],
        "blueStatus": ["IS (in service)", "PI (code not defined by the source)", "unset"],
    },
}
bio = io.BytesIO()
with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
    gz.write(json.dumps(doc, separators=(",", ":")).encode())
target = out_dir / "sf-parking.json.gz"
target.write_bytes(bio.getvalue())
digest = lambda b: hashlib.sha256(b).hexdigest()
spaces = sum(c[1] for c in census)
placed = [f for f in facilities if f["at"]]
lines = "".join(f"  {name} ({ds}), rows updated {asof}\n" for ds, name, asof in meta.values())
(out_dir / "sf-parking.NOTICE.txt").write_text(
    "sf-parking.json.gz - San Francisco parking supply: on-street spaces, city garages and lots,\n"
    "meters, kerb regulations and accessible (blue zone) spaces\n\n"
    f"Source: DataSF, SFMTA:\n{lines}"
    "License: Open Data Commons Public Domain Dedication and License (PDDL) 1.0\n"
    "         http://opendatacommons.org/licenses/pddl/1.0/\n"
    "Attribution (courtesy): City and County of San Francisco, SFMTA, via DataSF.\n"
    "Retrieved from:\n" + "".join(f"  {u}\n" for u in urls.values()) +
    "Source SHA-256:\n" + "".join(f"  {meta[k][0]} {digest(raw[k])}\n" for k in raw) +
    f"Produced by:   scripts/world-data/build-sf-parking.py ({VERSION})\n"
    f"Output SHA-256: {digest(target.read_bytes())} (sf-parking.json.gz)\n\n"
    f"Kept: {len(census)} street segments with {spaces} on-street spaces ({skipped.get('census', 0)} skipped); "
    f"{len(facilities)} city garages and lots with {sum(f['capacity'] for f in facilities)} spaces ({len(placed)} positioned); "
    f"{len(meters)} meters ({sum(1 for m in meters if m[4])} in city lots; {skipped.get('meters', 0)} skipped); "
    f"{len(regulations)} regulated kerb stretches ({skipped.get('regulations', 0)} skipped); "
    f"{len(blue)} blue zone signs ({skipped.get('blue', 0)} retired, removed or unplaced skipped).\n"
    "Carried: each segment's space count and line; each garage or lot's name, kind, owner, capacity, lanes and\n"
    "position; each meter's point, use (cap colour), state and whether it is in a lot; each regulated stretch's\n"
    "rule, limit, days, hours, permit areas and exemption and its line; each blue zone sign's point, street segment,\n"
    "status and space length; in the city file's local metre frame (sf-city.json.gz meta: x east, z south).\n"
    "Caveats from the sources: the census was counted 2008-2014 at 17 ft a space where the kerb is unmarked; the\n"
    "regulations are not comprehensively vetted (SFMTA); the meters' osp_id and orientation and 12 of the garages'\n"
    "and lots' positions came back empty; the blue zone status code PI is not defined by the source.\n"
)
print(f"{len(census)} segments / {spaces} spaces, {len(facilities)} facilities ({len(placed)} placed), {len(meters)} meters, "
      f"{len(regulations)} regulations, {len(blue)} blue; {target.stat().st_size} bytes; skipped {skipped}")

"""Rebuild the bounded Canberra test extract from an archived OSM API map."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

WAYS = {37526819, 37526820, 215140864, 673018080}
BBOX = "149.11790,-35.27860,149.11930,-35.27740"
DEST = Path(__file__).resolve().parents[1] / "eo-app/tests/osm-derived/v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--retrieved", type=datetime.datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.retrieved.tzinfo is None:
        parser.error("supply the original retrieval time including UTC offset")
    with args.source.open("rb") as f:
        raw = f.read((16 << 20) + 1)
    if len(raw) > 16 << 20:
        parser.error("map exceeds the package limit")
    data = json.loads(raw)
    bounds = data["bounds"]
    if [bounds[k] for k in ("minlon", "minlat", "maxlon", "maxlat")] != list(map(float, BBOX.split(","))):
        parser.error("unexpected source bounds")
    ways = {w["id"]: w for w in data["elements"] if w["type"] == "way" and w["id"] in WAYS}
    if ways.keys() != WAYS or any(w["nodes"][0] != w["nodes"][-1] for w in ways.values()):
        parser.error("expected four closed building ways")
    ids = {n for w in ways.values() for n in w["nodes"]}
    nodes = {n["id"]: n for n in data["elements"] if n["type"] == "node" and n["id"] in ids}
    if nodes.keys() != ids:
        parser.error("incomplete footprint")
    rows = []
    for records, keys in ((nodes, ("lat", "lon")), (ways, ("nodes", "tags"))):
        for key in sorted(records):
            entry = records[key]
            row = {k: entry[k] for k in ("type", "id", "version", *keys)}
            rows.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    clipped = ('{"elements":[\n' + ",\n".join(rows) + "\n]}\n").encode()
    notice = f"""Canberra campus footprint test fixture, osm-derived/v1
© OpenStreetMap contributors, https://www.openstreetmap.org/copyright
Offered under ODbL 1.0 https://opendatacommons.org/licenses/odbl/1-0/
Source https://api.openstreetmap.org/api/0.6/map.json?bbox={BBOX}
Retrieved {args.retrieved.isoformat()}
Source SHA-256 {hashlib.sha256(raw).hexdigest()}
canberra.json SHA-256 {hashlib.sha256(clipped).hexdigest()}
Four closed ways with tags and their {len(nodes)} supporting nodes.
Retains source IDs and versions. Omits unrelated features and editor metadata.
From native/ with the archived source, run
python3 tools/clip_planet_canberra.py map.json --retrieved {args.retrieved.isoformat()}
"""
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "canberra.json").write_bytes(clipped)
    (DEST / "canberra.NOTICE.txt").write_bytes(notice.encode())


if __name__ == "__main__":
    main()

"""Run the native OSM tag reviewer on local SourceNetwork tiles.

From native:
  ../qa-py/bin/python -B ../bin/osm_tiles.py --survey ../records/sixWalks ../check/sixWalks
  ../qa-py/bin/python -B ../bin/osm_tiles.py --survey roads.osm.gz tile_a.json tile_b.json

A survey directory contains <tile directory name>.json observations. A single
survey may contain {ways:{id:tags}}, Overpass {elements:[...]}, or OSM XML.
Only way tags are reviewed. Coordinates are vertices from the EO tile frame.
"""
import argparse
import gzip
from itertools import combinations
import json
import math
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

BOX = Path(__file__).resolve().parents[1]
REVIEWER = BOX / "creator/native/target-map/release/examples/osm_review"
if not REVIEWER.is_file():
    REVIEWER = BOX / "creator/native/target/release/examples/osm_review"
LOGS = BOX / "logs/global_tiles"
MODEL_FIELDS = (
    "highway", "name", "oneway", "lanes", "lanes_forward", "lanes_backward",
    "lanes_both_ways", "turn_lanes_forward", "turn_lanes_backward", "width_m",
    "surface", "layer", "bridge", "tunnel", "bike_left", "bike_right", "provenance",
    "bus_lane", "transit_counts", "kerbside_tracks", "bike_separated",
)


ACTIONS = {
    "missing_tags": "Find the original way survey and verify the source ID.",
    "lane_count_missing": "Check why an explicit source lane count is absent from the import.",
    "turn_role_disagreement": "Compare the imported movement for each lane with its tagged turn arrows.",
    "turn_role_unrepresented": "Check whether the tagged turn movement has a corresponding imported lane role.",
    "transit_lane_assignment": "Compare the tagged bus lane positions with the imported transit allocation.",
    "transit_lane_access": "Check which vehicles may use each restricted lane and at what times.",
    "building_passage_check": "Verify whether the route passes through a building and check its level.",
    "cycle_alignment": "Compare the mapped side or both sides with the imported bicycle facilities.",
    "cycle_separation_review": "Check the mapped cycle track and the imported separation from traffic.",
    "lane_count_conflict": "Compare the tagged total and directional counts with the imported lanes.",
    "source_trace_reversed": "Check whether the imported points reverse the mapped reference order.",
    "tile_trace_reversed": "Check the overlapping way geometry and side-specific tags in both tiles.",
    "direction_conflict": "Check the source node order and imported travel direction.",
    "tile_direction_disagreement": "Compare the orientation of the same way in adjacent tiles.",
    "tile_lane_split_disagreement": "Compare directional lane counts on the same oriented trace.",
    "tile_lane_disagreement": "Compare the imported lane counts across tile boundaries.",
    "survey_disagreement": "Compare the recorded tags and survey dates across tiles.",
    "lane_slots": "Check lane positions, including blank slots and combined movements.",
    "invalid_lane_count": "Verify the original lane count and units.",
    "directional_sum": "Check both directions and count a shared center lane once.",
    "oneway_width_only": "Confirm the lane count with a survey before accepting the estimate.",
    "shared_or_unsplit": "Check for a shared lane or a center turn lane.",
}


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def open_text(path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig")
    return path.open(encoding="utf-8-sig")


class JsonStream:
    """Decode one element at a time, including when a JSON file has no newlines."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = ""
        self.pos = 0
        self.decoder = json.JSONDecoder()

    def more(self):
        chunk = self.stream.read(65536)
        self.buffer = self.buffer[self.pos:] + chunk
        self.pos = 0
        return bool(chunk)

    def peek(self):
        while True:
            while self.pos < len(self.buffer):
                if self.buffer[self.pos] not in " \n\t\r":
                    return self.buffer[self.pos]
                self.pos += 1
            if not self.more():
                return ""

    def consume(self, symbol):
        if self.peek() != symbol:
            raise ValueError(f"Expected {symbol!r} in survey")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError:
                if not self.more():
                    raise
                continue
            # A number can straddle a chunk even if a prefix decodes.
            if end == len(self.buffer):
                if self.more():
                    continue
                end = len(self.buffer)
            self.pos = end
            return value

    def members(self, mapping):
        start, end = ("{", "}") if mapping else ("[", "]")
        self.consume(start)
        if self.peek() != end:
            while True:
                key = None
                if mapping:
                    key = self.value()
                    if not isinstance(key, str):
                        raise ValueError("Expected a survey object key")
                    self.consume(":")
                yield key
                if self.peek() != ",":
                    break
                self.consume(",")
        self.consume(end)

    def skip(self):
        if self.peek() in ("{", "["):
            for _ in self.members(self.peek() == "{"):
                self.skip()
        else:
            self.value()


def json_ways(stream, geometry=False):
    reader = JsonStream(stream)
    found = False
    for key in reader.members(True):
        if key not in ("ways", "elements"):
            reader.skip()
            continue
        if found:
            raise ValueError("Expected one survey format")
        found = True
        for way_id in reader.members(key == "ways"):
            row = reader.value()
            if key == "ways":
                yield (way_id, row, None) if geometry else (way_id, row)
            elif row.get("type") == "way":
                if not isinstance(row["id"], (str, int)) or isinstance(row["id"], bool):
                    raise ValueError("Expected a string or integer way ID")
                item = str(row["id"]), row.get("tags", {})
                if geometry:
                    points = row.get("geometry")
                    if not points and row.get("nodes"):
                        points = [str(node) for node in row["nodes"]]
                    yield (*item, points)
                else:
                    yield item
    if not found or reader.peek():
        raise ValueError("Expected an Observations ways map or Overpass elements array")


def xml_ways(stream, geometry=False):
    events = ElementTree.iterparse(stream, events=("start", "end"))
    _, root = next(events)
    if root.tag != "osm":
        raise ValueError("Expected a local OSM XML snapshot")
    for event, element in events:
        if event != "end" or element.tag not in ("node", "way", "relation", "bounds"):
            continue
        if element.tag == "way" and element.get("visible") != "false":
            tags = {tag.attrib["k"]: tag.attrib["v"] for tag in element.findall("tag")}
            item = element.attrib["id"], tags
            if geometry:
                yield (*item, [node.get("ref") for node in element.findall("nd")])
            else:
                yield item
        root.clear()


def survey_ways(path, geometry=False):
    name = path.name.lower().removesuffix(".gz")
    with open_text(path) as stream:
        if name.endswith((".xml", ".osm")):
            yield from xml_ways(stream, geometry)
        elif name.endswith(".json"):
            yield from json_ways(stream, geometry)
        else:
            raise ValueError(f"Unsupported local survey format {path}")


# A native source vertex may be rounded to a tenth of a metre on both axes.
# Require two spatially distinct anchors. A lone shared seam cannot give order.
MATCH_M = math.sqrt(2) * 0.1


def geographic_trace(frame, points):
    if not points:
        return []
    lat, lon = frame["center_lat"], frame["center_lon"]
    north, east = frame["m_per_deg_lat"], frame["m_per_deg_lon"]
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and
            math.isfinite(north) and math.isfinite(east) and north > 0 and east > 0):
        return []
    trace = []
    for x, z in points:
        y, x = lat - z / north, lon + x / east
        if not (-90 <= y <= 90 and math.isfinite(x)):
            return []
        trace.append([y, (x + 180) % 360 - 180])
    return trace


def local_trace(points, origin):
    lat, lon = origin
    east = 111320. * math.cos(math.radians(lat))
    return [(((x - lon + 180) % 360 - 180) * east, (y - lat) * 110574.)
            for y, x in points]


def station(point, line):
    """Find a unique contact on the other trace, including a cut inside a segment."""
    matched = []
    length = 0.
    for a, b in zip(line, line[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        span = math.hypot(dx, dy)
        if not span:
            continue
        t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (span * span)
        t = max(0., min(1., t))
        if math.hypot(point[0] - a[0] - t * dx, point[1] - a[1] - t * dy) <= MATCH_M:
            matched.append(length + t * span)
        length += span
    if not matched or max(matched) - min(matched) > 2 * MATCH_M:
        return None
    return matched[0]


def orientation(first, second):
    """Compare oriented endpoint pairs, or an unambiguous shared clipped span."""
    if len(first) < 2 or len(second) < 2:
        return None
    a, b = local_trace(first, first[0]), local_trace(second, first[0])
    if min(math.dist(line[0], line[-1]) for line in (a, b)) <= 2 * MATCH_M:
        return None
    forward = max(math.dist(a[0], b[0]), math.dist(a[-1], b[-1])) <= MATCH_M
    backward = max(math.dist(a[0], b[-1]), math.dist(a[-1], b[0])) <= MATCH_M
    if forward or backward:
        return "reversed" if backward and not forward else "ordered" if forward and not backward else None
    # Clips can share an interior vertex or land between surveyed vertices.
    # Compare every shared anchor, rejecting loops, crossings and mixed order.
    matches = []
    for line, other, swap in ((a, b, False), (b, a, True)):
        length = 0.
        for i, point in enumerate(line):
            if i:
                length += math.dist(line[i-1], point)
            s = station(point, other)
            if s is not None:
                matches.append((s, length) if swap else (length, s))
    if len(matches) < 2:
        return None
    matches.sort()
    if matches[-1][0] - matches[0][0] <= 2 * MATCH_M:
        return None
    delta = matches[-1][1] - matches[0][1]
    if abs(delta) <= 2 * MATCH_M:
        return None
    direction = 1 if delta > 0 else -1
    if any((q[1] - p[1]) * direction < -2 * MATCH_M for p, q in zip(matches, matches[1:])):
        return None
    return "ordered" if direction > 0 else "reversed"


def xml_coordinates(path, refs):
    """Resolve named nodes in a second pass without retaining the whole map."""
    needed = {node for nodes in refs.values() for node in nodes}
    if not needed:
        return {}
    coords = {}
    with open_text(path) as stream:
        events = ElementTree.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        for event, elem in events:
            if event != "end" or elem.tag not in ("node", "way", "relation", "bounds"):
                continue
            if elem.tag == "node" and elem.get("id") in needed and elem.get("visible") != "false":
                if elem.get("lat") is not None and elem.get("lon") is not None:
                    coords[elem.get("id")] = [float(elem.get("lat")), float(elem.get("lon"))]
                    if len(coords) == len(needed):
                        break
            root.clear()
    return {way: [coords[node] for node in nodes] for way, nodes in refs.items()
            if len(nodes) >= 2 and all(node in coords for node in nodes)}


def json_coordinates(path, refs):
    """Overpass out body can supply node references instead of inline geometry."""
    needed = {node for nodes in refs.values() for node in nodes}
    if not needed:
        return {}
    coords = {}
    with open_text(path) as stream:
        reader = JsonStream(stream)
        for key in reader.members(True):
            if key != "elements":
                reader.skip()
                continue
            for _ in reader.members(False):
                row = reader.value()
                if row.get("type") == "node" and str(row.get("id")) in needed:
                    coords[str(row["id"])] = row
    return {way: raw_trace([coords[node] for node in nodes]) for way, nodes in refs.items()
            if len(nodes) >= 2 and all(node in coords for node in nodes)}


def raw_trace(points):
    if not points:
        return []
    if any(not isinstance(p, dict) or not all(type(p.get(k)) in (int, float)
               for k in ("lat", "lon")) or not -90 <= p["lat"] <= 90
               or not -180 <= p["lon"] <= 180 for p in points):
        return []
    return [[p["lat"], p["lon"]] for p in points]


def endpoints(trace):
    return [trace[0], trace[-1]] if len(trace) >= 2 else []


def location(frame, points):
    trace = geographic_trace(frame, points)
    if not trace:
        return None
    return [dict(vertex_index=i, lat=round(trace[i][0], 8), lon=round(trace[i][1], 8))
            for i in sorted({0, len(trace) // 2, len(trace) - 1})]


def tiles(inputs):
    paths = set()
    for item in inputs:
        if item.is_dir():
            paths.update(p.resolve() for p in item.rglob("source.json"))
        elif item.is_file():
            paths.add(item.resolve())
        else:
            raise ValueError(f"Missing tile {item}")
    if not paths:
        raise ValueError("No SourceNetwork JSON tiles found")
    return sorted(paths)


def source(path):
    tile = json.loads(path.read_bytes())
    ways = {}
    for way in tile["ways"]:
        key = way["id"]
        if not isinstance(key, str) or not key or key in ways:
            raise ValueError(f"Invalid or repeated source way ID in {path}")
        ways[key] = way
    return tile["frame"], ways


def index_survey(db, path, scope):
    if not path.is_file():
        return
    xml = path.name.lower().removesuffix(".gz").endswith((".xml", ".osm"))
    refs, traces = {}, {}
    for way_id, tags, geometry in survey_ways(path, geometry=True):
        if not isinstance(tags, dict) or not all(isinstance(v, str) for v in tags.values()):
            raise ValueError(f"Invalid OSM tag values for {way_id} in {path}")
        if db.execute("SELECT 1 FROM requested WHERE id=?", (way_id,)).fetchone() is None:
            continue
        value = encode(tags)
        existing = db.execute("SELECT raw FROM tags WHERE scope=? AND id=?", (scope, way_id)).fetchone()
        if existing is None:
            db.execute("INSERT INTO tags VALUES (?,?,?)", (scope, way_id, value))
        elif existing[0] != value:
            raise ValueError(f"Conflicting observations for way {way_id} in {path}")
        if geometry:
            target = refs if xml or isinstance(geometry[0], str) else traces
            if way_id in target and target[way_id] != geometry:
                raise ValueError(f"Conflicting geometry for way {way_id} in {path}")
            target[way_id] = geometry
    if xml:
        traces = xml_coordinates(path, refs)
    else:
        traces = {way: raw_trace(geometry) for way, geometry in traces.items()}
        traces.update(json_coordinates(path, refs))
    db.executemany("INSERT INTO traces VALUES (?,?,?)",
                   ((scope, k, encode(v)) for k, v in traces.items() if v))


def evaluate(reviewer, tile, observations, temp):
    survey = temp / "survey.json"
    survey.write_text(encode({"ways": observations}))
    result = subprocess.run([reviewer, tile, survey], capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"Reviewer failed for {tile}: {result.stderr.decode(errors='replace').strip()}")
    return json.loads(result.stdout)


def flag(db, way_id, issue, evidence):
    kind = issue["kind"]
    keys = sorted(issue["keys"])
    db.execute("INSERT INTO issues VALUES (?,?,?,?,?)",
               (way_id, kind, encode(keys), issue["severity"], encode(evidence)))


def review_tile(db, path, scope, survey, reviewer, temp):
    frame, ways = source(path)
    observed = {}
    for way_id in ways:
        row = db.execute("SELECT raw FROM tags WHERE scope=? AND id=?", (scope, way_id)).fetchone()
        if row is not None:
            observed[way_id] = json.loads(row[0])
    facts = evaluate(reviewer, path, observed, temp)
    if facts.keys() != ways.keys():
        raise ValueError(f"Reviewer returned different way IDs for {path}")
    for way_id, way in ways.items():
        fact = facts[way_id]
        tags = observed.get(way_id)
        evidence = dict(tile=str(path), survey=str(survey), tags=tags,
                        model={key: way[key] for key in MODEL_FIELDS if key in way},
                        location=location(frame, way["points"]),
                        basis={key: fact[key] for key in ("direction", "lane_count", "mapped_total", "surface")})
        trace = geographic_trace(frame, way["points"])
        raw = db.execute("SELECT points FROM traces WHERE scope=? AND id=?", (scope, way_id)).fetchone()
        if raw and orientation(trace, json.loads(raw[0])) == "reversed":
            evidence["trace_order"] = dict(imported=endpoints(trace), osm=endpoints(json.loads(raw[0])))
            flag(db, way_id, dict(kind="source_trace_reversed", severity="review", keys=[]), evidence)
        db.execute("INSERT INTO appearances VALUES (?,?,?,?,?,?,?)",
                   (way_id, str(path), encode(tags), way["oneway"], way.get("lanes"),
                    encode(evidence), encode(trace)))
        for issue in fact["issues"]:
            flag(db, way_id, issue, evidence)


def cross_tile(db):
    # Different imports or surveys deserve review, even when an individual
    # tile has no native discrepancy. Missing observations remain missing.
    for way_id, directions, surveys, lane_counts in db.execute("""
            SELECT id, count(DISTINCT direction),
                   count(DISTINCT CASE WHEN raw != 'null' THEN raw END),
                   count(DISTINCT lanes)
            FROM appearances GROUP BY id HAVING count(*) > 1"""):
        checks = []
        if directions > 1:
            checks.append(dict(kind="tile_direction_disagreement", severity="review", keys=["oneway"]))
        if lane_counts > 1:
            checks.append(dict(kind="tile_lane_disagreement", severity="review", keys=["lanes"]))
        if surveys > 1:
            checks.append(dict(kind="survey_disagreement", severity="review", keys=[]))
        for issue in checks:
            for (evidence,) in db.execute("SELECT evidence FROM appearances WHERE id=?", (way_id,)):
                flag(db, way_id, issue, json.loads(evidence))
        rows = db.execute("SELECT evidence, trace FROM appearances WHERE id=? ORDER BY tile", (way_id,))
        for first, second in combinations(rows, 2):
            a, b = json.loads(first[1]), json.loads(second[1])
            order = orientation(a, b)
            if order is None:
                continue
            pair = [json.loads(first[0]), json.loads(second[0])]
            keys = ["lanes_forward", "lanes_backward"]
            if order == "reversed":
                kind = "tile_trace_reversed"
                keys = []
            else:
                split = [tuple(row["model"].get(k) for k in keys) for row in pair]
                if None in split[0] + split[1] or split[0] == split[1]:
                    continue
                kind = "tile_lane_split_disagreement"
            for evidence, points in zip(pair, (a, b)):
                evidence["trace_order"] = dict(imported=endpoints(points))
                flag(db, way_id, dict(kind=kind, severity="review", keys=keys), evidence)


def write_report(db, path, count):
    def total(sql):
        return db.execute(sql).fetchone()[0]

    coverage = dict(tiles=count, occurrences=total("SELECT count(*) FROM appearances"),
                    distinct_ways=total("SELECT count(*) FROM requested"),
                    missing_observations=total("SELECT count(*) FROM appearances WHERE raw='null'"),
                    flagged_ways=total("SELECT count(DISTINCT id) FROM issues"),
                    by_kind=dict(db.execute("""SELECT kind,count(*) FROM
                        (SELECT DISTINCT id,kind,keys FROM issues) GROUP BY kind ORDER BY kind""")))
    with path.open("w", encoding="utf-8") as output:
        output.write('{"coverage":' + encode(coverage) + ',"flags":[\n')
        first = True
        for way_id, kind, keys, severity in db.execute("""
                SELECT DISTINCT id,kind,keys,severity FROM issues ORDER BY id,kind,keys,severity"""):
            if not first:
                output.write(",\n")
            first = False
            fields = json.loads(keys)
            row = dict(source_key=f"osm:way:{way_id}", osm_way_ids=[way_id],
                       kind=kind, severity=severity, keys=fields,
                       id=encode([way_id, kind, fields]))
            if kind in ACTIONS:
                row["action"] = ACTIONS[kind]
            output.write(encode(row)[:-1] + ',"evidence":[')
            records = db.execute("""SELECT DISTINCT evidence FROM issues
                WHERE id=? AND kind=? AND keys=? AND severity=? ORDER BY evidence""",
                                 (way_id, kind, keys, severity))
            for i, (evidence,) in enumerate(records):
                if i:
                    output.write(",")
                output.write(evidence)
            output.write("]}")
        output.write("\n]}\n")
    return coverage


def run(inputs, survey, output, reviewer=REVIEWER):
    paths = tiles(inputs)
    if not survey.exists():
        raise ValueError(f"No survey at {survey}")
    surveys = [survey / ((p.parent.name if p.name == "source.json" else p.stem) + ".json")
               if survey.is_dir() else survey for p in paths]
    if output.resolve() in paths or output.resolve() in {s.resolve() for s in surveys}:
        raise ValueError("Output would overwrite an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work)
        db = sqlite3.connect(temp / "index.sqlite")
        try:
            db.executescript("""
                PRAGMA temp_store=FILE;
                PRAGMA cache_size=-4096;
                CREATE TABLE requested(id TEXT PRIMARY KEY);
                CREATE TABLE tags(scope TEXT,id TEXT,raw TEXT,PRIMARY KEY(scope,id));
                CREATE TABLE traces(scope TEXT,id TEXT,points TEXT,PRIMARY KEY(scope,id));
                CREATE TABLE appearances(id TEXT,tile TEXT,raw TEXT,direction TEXT,lanes INTEGER,evidence TEXT,trace TEXT);
                CREATE INDEX by_way ON appearances(id);
                CREATE TABLE issues(id TEXT,kind TEXT,keys TEXT,severity TEXT,evidence TEXT);
                CREATE INDEX by_issue ON issues(id,kind,keys,severity);
            """)
            for path in paths:
                _, ways = source(path)
                db.executemany("INSERT OR IGNORE INTO requested VALUES (?)", ((k,) for k in ways))
            for file in sorted(set(surveys)):
                index_survey(db, file, str(file))
            for path, file in zip(paths, surveys):
                review_tile(db, path, str(file), file, reviewer, temp)
            cross_tile(db)
            stage = temp / "queue.json"
            coverage = write_report(db, stage, len(paths))
            os.replace(stage, output)
            return coverage
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", nargs="+", type=Path, help="SourceNetwork files or directories")
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=LOGS / "queue.json")
    parser.add_argument("--reviewer", type=Path, default=REVIEWER)
    args = parser.parse_args()
    try:
        print(encode(run(args.tiles, args.survey, args.output, args.reviewer)))
    except (OSError, ValueError, KeyError, ElementTree.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

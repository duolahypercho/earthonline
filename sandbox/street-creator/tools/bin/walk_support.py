"""Independent surface evidence for the flags from walk_coverage.py.

Run with qa-py/bin/python -B bin/walk_support.py LABEL after walk_coverage.py.
The original records are preserved. A witness describes one geometric route
between transverse stations, without certifying access rights or walkability.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import shapely as sp

from spatial import load_glb_meshes, root

WALK = {"sidewalk", "plaza", "curb_ramp", "driveway_apron"}
ROAD = {"asphalt", "gutter", "junction_pad", "bike_lane", "parking_lot"}
CURB = {"curb_top", "curb_top_red"}
RADIUS = 0.6095
SEAM = 0.001
STEP = 0.05
SEARCH = 8.0
MIN_SPAN = 1.5


class Uncertain(ValueError):
    """Insufficient evidence for an end-to-end surface witness."""


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surfaces(folder, axis):
    """Extract the street and halo directly in the export's east/north frame."""
    lo, hi = np.array(axis.bounds).reshape(2, 2)
    groups = {"walk": [], "road": [], "curb": []}
    for file in ("street.glb", "horizon.glb"):
        for mesh in load_glb_meshes(folder / file).values():
            tag = mesh["tag"].removeprefix("halo_")
            if tag not in WALK | ROAD | CURB:
                continue
            xyz = mesh["pos"][mesh["tris"]].astype(float)
            xy = xyz[:, :, :2]
            take = ((xy.min(1) <= hi + SEARCH) & (xy.max(1) >= lo - SEARCH)).all(1)
            xyz = xyz[take]
            if not np.isfinite(xyz).all():
                raise Uncertain("nonfinite triangle")
            group = "walk" if tag in WALK else "road" if tag in ROAD else "curb"
            groups[group].append(xyz)
    polygons = {}
    faces = None
    for kind, arrays in groups.items():
        if not arrays:
            polygons[kind] = sp.Polygon()
            continue
        xyz = np.concatenate(arrays)
        tri = sp.polygons(xyz[:, :, :2])
        valid = sp.area(tri) > 1e-8
        polygons[kind] = sp.union_all(tri[valid], grid_size=0.00005)
        if kind == "walk":
            faces = xyz[valid]
    if faces is None or not len(faces):
        raise Uncertain("no pedestrian triangles in the search area")
    walls = [sp.make_valid(sp.Polygon(b["footprint_xy"]))
             for b in read(folder / "buildings.json")["buildings"]]
    polygons["wall"] = sp.union_all(walls, grid_size=0.00005)
    return faces, polygons


def cross_section(axis, at_start):
    points = sp.get_coordinates(axis)
    if not at_start:
        points = points[::-1]
    start = points[0]
    direction = points[1] - start
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    return sp.LineString([start - normal * SEARCH, start + normal * SEARCH])


def connected(base, gates, radius):
    parts = sp.get_parts(sp.buffer(base, -radius - SEAM, quad_segs=6))
    choices = parts[sp.intersects(parts, gates[0]) & sp.intersects(parts, gates[1])]
    if len(choices) > 1:
        raise Uncertain("several possible side paths join the end stations")
    return choices[0] if len(choices) else None


def path_in(region, base, axis, gates):
    """Find a trace on eroded support, then verify its actual swept clearance."""
    lo, hi = np.array(region.bounds).reshape(2, 2)
    if np.prod(np.ceil((hi - lo) / STEP)) > 8_000_000:
        raise Uncertain("route search too large for the 5 cm grid")
    grid = np.meshgrid(*(np.arange(a, b, STEP) for a, b in zip(lo, hi)))
    mask = sp.contains_xy(region, *grid)
    nodes = np.column_stack([a[mask] for a in grid])
    indices = np.full(mask.shape, -1)
    indices[mask] = np.arange(len(nodes))
    points = sp.points(nodes)
    clearance = sp.distance(points, base.boundary)
    cost = 1.0 + 0.25 / (clearance - 0.60) ** 2 + 0.05 * sp.distance(points, axis) ** 2
    edges = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        other = np.roll(indices, (dy, dx), axis=(0, 1))
        both = (indices >= 0) & (other >= 0)
        a, b = indices[both], other[both]
        local = np.linalg.norm(nodes[a] - nodes[b], axis=1) < STEP * 1.5
        a, b = a[local], b[local]
        edges.append((a, b, (cost[a] + cost[b]) * np.hypot(dx, dy)))
    a, b, weight = [np.concatenate(v) for v in zip(*edges)]
    graph = csr_matrix((weight, (a, b)), shape=(len(nodes), len(nodes)))

    def anchor(gate):
        nearby = np.flatnonzero(sp.distance(points, gate) <= STEP * 0.75)
        if not len(nearby):
            raise Uncertain("no grid anchor at the end station")
        return nearby[np.argmin(cost[nearby])]

    start, end = map(anchor, gates)
    if start == end:
        raise Uncertain("end stations too close for a distinct route")
    dist, prev = dijkstra(graph, indices=start, directed=False, return_predecessors=True)
    if not np.isfinite(dist[end]):
        raise Uncertain("no continuous route on the eroded grid")
    order = [end]
    while order[-1] != start:
        order.append(prev[order[-1]])
    route = sp.LineString(nodes[order[::-1]]).simplify(0.02)
    # Extend the two grid anchors to the exact surveyed end stations.
    endpoints = [g.interpolate(g.project(sp.Point(p))).coords[0]
                 for g, p in zip(gates, [route.coords[0], route.coords[-1]])]
    return sp.LineString([endpoints[0], *route.coords, endpoints[1]])


def grade_evidence(faces, line):
    triangles = sp.polygons(faces[:, :, :2])
    tree = sp.STRtree(triangles)
    touched = tree.query(line, predicate="intersects")
    pieces = sp.intersection(triangles[touched], line)
    covered = sp.union_all(pieces)
    gaps = sp.get_parts(line.difference(sp.buffer(covered, 1e-7, quad_segs=1)))
    largest = max((p.length for p in gaps), default=0.0)
    if largest > SEAM:
        raise Uncertain(f"uncovered center trace interval of {largest:.4f} m")
    station = np.linspace(0, line.length, int(np.ceil(line.length / 0.025)) + 1)
    pts = sp.line_interpolate_point(line, station)
    ix, ids = tree.query(pts, predicate="intersects")
    ab = faces[ids, 1:] - faces[ids, :1]
    delta = sp.get_coordinates(pts)[ix] - faces[ids, 0, :2]
    uv = np.einsum("ij,ijk->ik", delta, np.linalg.inv(ab[:, :, :2]))
    h = faces[ids, 0, 2] + np.sum(uv * ab[:, :, 2], axis=1)
    height = np.full(len(pts), -np.inf)
    np.maximum.at(height, ix, h)
    if not np.isfinite(height).all():
        raise Uncertain("one or more height samples have no support")
    change = np.abs(np.diff(height))
    if change.max() > 0.025:
        raise Uncertain(f"height discontinuity of {change.max():.4f} m in 25 mm")
    return dict(height_samples=len(pts), largest_seam_m=largest,
                uncovered_trace_m=sum(t.length for t in gaps),
                max_height_change_m=float(change.max()),
                max_sample_grade_pct=float(np.max(change / np.diff(station)) * 100))


def witness(axis, faces, polygons):
    walk = polygons["walk"].intersection(axis.buffer(SEARCH)).difference(polygons["wall"])
    if walk.is_empty:
        raise Uncertain("no uncovered walk surface")
    # Match door_to_street.py's seam tolerance and strict 1.219 m body.
    base = sp.buffer(walk, SEAM, quad_segs=2)
    gates = [cross_section(axis, side) for side in (True, False)]
    region = connected(base, gates, RADIUS)
    if region is None:
        raise Uncertain("no single full-width component reaches both end stations")
    line = path_in(region, base, axis, gates)
    if not region.covers(line):
        raise Uncertain("trace leaves the supported component")
    distances = {name: line.distance(poly) for name, poly in polygons.items()
                 if name != "walk" and not poly.is_empty}
    margin = min([line.distance(base.boundary) - SEAM, *distances.values()])
    if margin < RADIUS:
        raise Uncertain(f"minimum swept radius is {margin:.4f} m")
    stations = sp.line_interpolate_point(axis, np.linspace(0, axis.length,
                                                           int(np.ceil(axis.length / 0.1)) + 1))
    offset = float(sp.distance(stations, line).max())
    if offset > SEARCH or line.length > axis.length * 1.5:
        raise Uncertain("trace deviates too far from the mapped path")
    evidence = grade_evidence(faces, line)
    evidence.update(trace_xy_m=sp.get_coordinates(line).tolist(),
                    trace_length_m=line.length, min_clear_width_m=2 * margin,
                    clearance_m=distances, max_station_offset_m=offset,
                    max_cross_section_miss_m=max(g.distance(sp.Point(p))
                        for g, p in zip(gates, [line.coords[0], line.coords[-1]])),
                    mapped_length_m=axis.length)
    return evidence


def registered_axis(row, source, origin, refs):
    way = source[row["id"]]
    coords = (np.array(way["points"]) - origin) * [1, -1]
    if not np.isfinite(coords).all() or not np.allclose(coords, row["points"], rtol=0, atol=.001):
        raise Uncertain("coverage geometry differs from the registered source")
    path = sp.LineString(coords)
    node_ids = []
    kind = "source.json"
    original = refs.get(row["id"])
    if original is not None and all(p is not None for p in original["xy"]):
        ref = sp.LineString(original["xy"])
        if (path.hausdorff_distance(ref) <= SEARCH
                and max(sp.Point(path.coords[i]).distance(sp.Point(ref.coords[i]))
                        for i in (0, -1)) <= 0.10):
            path = ref
            node_ids = original["refs"]
            kind = "reference_nodes"
    if not path.is_simple or path.length < MIN_SPAN or not np.isfinite(path.length):
        raise Uncertain("invalid or ambiguous mapped axis")
    return path, kind, node_ids


def review(folder, row, source, net, origin, refs):
    key = row["id"]
    hosts = [c for c in net if key in c["sidewalk_evidence"]["folded_footway_ids"]]
    result = dict(place=folder.name, osm_id=key, raw_flag=row, status="uncertain",
                  host_way_ids=sorted({k for c in hosts for k in c["source_way_ids"]}))
    try:
        if row["status"] != "folded" or not hosts:
            raise Uncertain("no registered folded host")
        if row["tag"] not in ("footway", "path", "pedestrian") or row["sidewalk"] == "crossing":
            raise Uncertain("outside the pedestrian sidewalk scope")
        axis, kind, nodes = registered_axis(row, source, origin, refs)
        result.update(axis_source=kind, osm_node_ids=nodes,
                      axis_xy_m=sp.get_coordinates(axis).tolist())
        faces, polygons = surfaces(folder, axis)
        evidence = witness(axis, faces, polygons)
        route = sp.LineString(evidence["trace_xy_m"])
        if not any(sp.LineString((np.array(c["points"]) - origin) * [1, -1]).distance(route)
                   <= SEARCH * 2 for c in hosts):
            raise Uncertain("trace lacks a nearby folded host")
        result.update(status="offset_supported", evidence=evidence)
    except (Uncertain, KeyError, ValueError, sp.GEOSException, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    return result


def run(label):
    base = root / "check" / label
    folders = sorted(base.glob("place_*"))
    if not folders:
        raise ValueError(f"no tiles in {base}")
    out = dict(label=label, schema=1, frame="local east/north m", radius_m=RADIUS,
               min_span_m=MIN_SPAN, search_m=SEARCH, seam_tolerance_m=SEAM,
               grid_m=STEP, review_only=True, tiles=[], results=[], below_threshold=[])
    for folder in folders:
        coverage = root / "logs/walk_coverage" / label / (folder.name + ".json")
        rows = [r for r in read(coverage) if r["missing"]]
        out["tiles"].append(folder.name)
        if not rows:
            continue
        source = {w["id"]: w for w in read(folder / "source.json")["ways"]}
        network = read(folder / "network.json")["corridors"]
        origin = np.array(read(folder / "metadata.json")["origin_game_xyz"])[[0, 2]]
        reference = root / "logs" / f"reference_nodes_{folder.name[6:]}.json"
        refs = {w["id"]: w for w in read(reference)["ways"]} if reference.is_file() else {}
        files = [coverage, *(folder / f for f in ("street.glb", "horizon.glb", "source.json",
                   "network.json", "buildings.json", "metadata.json"))]
        if reference.is_file():
            files.append(reference)
        hashes = {str(p.relative_to(root)): digest(p) for p in files}
        for row in rows:
            if max(b - a for a, b in row["missing"]) < MIN_SPAN:
                out["below_threshold"].append(dict(place=folder.name, raw_flag=row))
                continue
            item = review(folder, row, source, network, origin, refs)
            item["inputs_sha256"] = hashes
            out["results"].append(item)
            print(folder.name, row["id"], item["status"], item.get("reason", ""))
    out["counts"] = {k: sum(r["status"] == k for r in out["results"])
                     for k in ("offset_supported", "uncertain")}
    output = root / "logs/walk_support" / (label + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(output, out["counts"], "below threshold", len(out["below_threshold"]))


def self_test():
    axis = sp.LineString([(0., 0.), (10., 0.)])
    def strip(lo, hi, width=2., z=0.):
        a, b, c, d = [(x, y, z) for x, y in
                      ((lo, 2.), (hi, 2.), (hi, 2. + width), (lo, 2. + width))]
        return [[a, b, c], [a, c, d]]

    def test(faces, road=None):
        xyz = np.array(faces)
        walk = sp.union_all(sp.polygons(xyz[:, :, :2]))
        return witness(axis, xyz, dict(walk=walk, wall=sp.Polygon(),
                       curb=sp.Polygon(), road=sp.Polygon() if road is None else road))

    full = strip(-2., 12.)
    result = test(full)
    assert result["min_clear_width_m"] >= RADIUS * 2
    assert result["max_station_offset_m"] > 2.0
    assert result["largest_seam_m"] == 0
    for sample, road, reason in [
        (strip(-2., 4.) + strip(4.01, 12.), None, "component"),
        (strip(-2., 12., 1.20), None, "component"),
        (strip(-2., 4.) + strip(4., 12., z=.1), None, "discontinuity"),
        (full, sp.box(4., 2., 5., 4.), "swept radius"),
    ]:
        try:
            test(sample, road)
        except Uncertain as exc:
            assert reason in str(exc), str(exc)
        else:
            raise AssertionError(f"expected uncertainty for {reason}")
    print("5 synthetic surface checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.label:
        if args.label in (".", "..") or Path(args.label).name != args.label:
            parser.error("use a single build label")
        run(args.label)
    elif not args.self_test:
        parser.error("provide a build label or --self-test")

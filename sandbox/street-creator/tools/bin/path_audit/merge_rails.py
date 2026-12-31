"""Collapse coincident public stair rails in a pinned, installed overlay.

The original walking and wall geometry is kept byte-for-byte at the JSON
value level. The generated recipe can be passed to install_walks.py with
the original pre-repair source, never layered over an installed repair.
"""
import argparse
import collections
import json

import numpy as np
import shapely as sp

from stair_overlay import ROOT, Floor, read, load_glb_meshes, fingerprint


def source_ways(flight):
    value = flight["building"]
    if not value.startswith("osm:"):
        raise ValueError(f"Expected a mapped public flight, got {value}")
    ids = value[4:].split("+")
    if not all(k.isdigit() for k in ids):
        raise ValueError("Invalid OSM way IDs")
    return ids


def merge(rails, risers):
    groups = collections.defaultdict(list)
    for row in rails:
        profile = tuple(tuple(row[key]) for key in ["direction", "edges", "heights"])
        bands = tuple(tuple(band) for band in row["flight_bands"])
        groups[profile, bands].append(row)
    result = []
    for members in groups.values():
        ids = sorted(k for row in members for k in source_ways(row))
        if len(members) not in (1, 2) or len(ids) != len(members):
            raise ValueError(f"Unrecognized flight group {ids}")
        merged = dict(members[0], shared_center=len(members) == 2, source_ways=ids)
        origin = np.asarray(members[0]["origin"])
        axis = np.asarray(merged["direction"])
        side = np.array([-axis[1], axis[0]])
        assert abs(np.linalg.norm(axis) - 1.) < 1.e-8
        spans = []
        for row in members:
            offset = np.asarray(row["origin"]) - origin
            if abs(offset @ axis) > 1.e-6:
                raise ValueError(f"Staggered runs cannot share one rail {ids}")
            across = offset @ side
            spans.append((across - row["half_width_m"], across + row["half_width_m"]))
        left, right = min(row[0] for row in spans), max(row[1] for row in spans)
        # A common profile alone is insufficient. Each riser must be a
        # single full-width slab with the same endpoints on every step.
        for s, lo, hi in zip(merged["edges"], merged["heights"], merged["heights"][1:]):
            station = (risers[:, :, :2] - origin) @ axis
            level = risers[:, :, 2]
            correct = ((np.max(abs(station - s), axis=1) < 1.e-6) &
                       (np.min(level, axis=1) >= lo - 1.e-6) &
                       (np.max(level, axis=1) <= hi + 1.e-6))
            if not np.any(correct):
                raise ValueError(f"No corresponding slab at {s} for {ids}")
            pts = risers[correct].reshape(-1, 3)
            across = (pts[:, :2] - origin) @ side
            if not np.allclose([across.min(), across.max()], [left, right], atol=1.e-6):
                raise ValueError(f"Riser width differs from lane envelope {ids}")
            surface = sp.union_all(sp.polygons(np.column_stack([across, pts[:, 2]]).reshape(-1, 3, 2)))
            if surface.symmetric_difference(sp.box(left, lo, right, hi)).area > 1.e-6:
                raise ValueError(f"Riser contains a break at {s} for {ids}")
        if len(members) == 2:
            merged["building"] = "osm:" + "+".join(ids)
            merged["origin"] = (origin + side * ((left + right) / 2)).tolist()
            merged["half_width_m"] = float((right - left) / 2)
        if len(members) == 1:
            merged = dict(members[0])
        result.append(merged)
    assert sorted(k for row in result for k in source_ways(row)) == sorted(
        k for row in rails for k in source_ways(row))
    return result


def exported_floor(folder):
    meshes = load_glb_meshes(folder / "street.glb")
    def faces(tag):
        return np.concatenate([m["pos"][m["tris"]].astype(float)
                               for m in meshes.values() if m["tag"] == tag])
    return Floor(faces("sidewalk")), faces("curb_face"), faces("handrail")


def rail_bands(metal, flight):
    origin = np.asarray(flight["origin"])
    axis = np.asarray(flight["direction"])
    side = np.array([-axis[1], axis[0]])
    delta = metal[:, :, :2] - origin
    stations, offsets = delta @ axis, delta @ side
    lo, hi = flight["edges"][0], flight["edges"][-1]
    valid = ((stations.min(axis=1) >= lo - .03) & (stations.max(axis=1) <= hi + .03) &
             (abs(offsets).max(axis=1) <= flight["half_width_m"] + .015))
    # Reconstruct metal width intervals along the transverse axis. This
    # sees the paired center rails independently even at identical heights.
    bands = sorted((float(p.min()), float(p.max())) for p in offsets[valid])
    groups = []
    for start, end in bands:
        if groups and start <= groups[-1][1] + .0002:
            groups[-1][1] = max(groups[-1][1], end)
        else:
            groups.append([start, end])
    return groups


def flight_checks(flight, floor, risers, metal, standards):
    origin = np.asarray(flight["origin"])
    axis = np.asarray(flight["direction"])
    normal = np.array([-axis[1], axis[0]])
    edges = np.asarray(flight["edges"])
    levels = np.asarray(flight["heights"])
    half = flight["half_width_m"]
    depth = standards["stair-landing-depth"]
    # Stay inside both outer edge strips and sample through the original
    # center gap, where separate lane probes can miss an interrupted tread.
    s = np.arange(edges[0] - depth + .0125, edges[-1] + depth, .025)
    s = s[np.min(abs(s[:, None] - edges), axis=1) > .002]
    lateral = np.linspace(-half + .025, half - .025, 41)
    xy = origin + s[:, None, None] * axis + lateral[None, :, None] * normal
    z = floor.height(xy.reshape(-1, 2), .00015).reshape(len(s), len(lateral))
    expected = levels[np.searchsorted(edges, s)]
    error = abs(z - expected[:, None])
    require = np.isfinite(z)
    if not require.all() or np.max(error) > .001:
        raise ValueError(f"Unsupported exported flight {flight['building']}")
    riser_checks = []
    delta = risers[:, :, :2] - origin
    stations = delta @ axis
    offsets = delta @ normal
    for edge, a, b in zip(edges, levels, levels[1:]):
        match = (np.max(abs(stations - edge), axis=1) < .0002)
        match &= (abs(offsets).max(axis=1) <= half + .0002)
        match &= (risers[:, :, 2].min(axis=1) >= a - .0002)
        match &= (risers[:, :, 2].max(axis=1) <= b + .0002)
        if not np.any(match):
            raise ValueError(f"Missing exported riser {edge}")
        v = risers[match]
        height = np.ptp(v[:, :, 2])
        width = np.ptp(offsets[match])
        if abs(height - (b - a)) > .0002 or abs(width - 2. * half) > .0002:
            raise ValueError("Exported step dimensions changed")
        riser_checks.append(dict(station_m=float(edge), rise_m=float(height), width_m=float(width)))
    grip = float(np.mean(standards["public-stair-circular-handrail"]["diameter"]))
    cheek = grip + .014
    clear = half - cheek / 2 - grip if flight.get("shared_center", False) else 2. * half - cheek - grip
    return dict(ways=source_ways(flight), width_m=2. * half, estimated_clear_width_m=clear,
                estimated_lane_count=2 if flight.get("shared_center", False) else 1,
                existing_rail_offsets_m=rail_bands(metal, flight),
                expected_rail_centers_m=([-half + cheek / 2, 0., half - cheek / 2]
                                         if flight.get("shared_center", False) else [-half + cheek / 2, half - cheek / 2]),
                stations=len(s), floor_samples=int(z.size), uncovered=int((~require).sum()),
                peak_floor_error_mm=float(error.max() * 1000),
                peak_crossfall_pct=float(np.max(abs(z[:, 0] - z[:, -1])) * 100 / np.ptp(lateral)),
                risers=riser_checks)

def routes(folder, floor):
    origin = np.asarray(read(folder, "metadata")["origin_game_xyz"])[::2]
    layout = read(folder, "layout")["trimmed_corridors"]
    sections = read(folder, "sections")
    report = {}
    for i in (109, 112, 113):
        row, section = layout[i], sections[i]
        line = sp.LineString((np.asarray(row["centerline"]) - origin) * [1, -1])
        s = np.arange(.025, line.length, .05)
        def at(x):
            return sp.get_coordinates(sp.line_interpolate_point(line, np.clip(x, 0., line.length)))
        heading = at(s + .04) - at(s - .04)
        side = np.column_stack([-heading[:, 1], heading[:, 0]]) / np.linalg.norm(heading, axis=1)[:, None]
        left, right = [section["carriage_" + k + "_m"] * row[k + "_scale"] * .79
                       for k in ["left", "right"]]
        xy = np.stack([at(s) + left * side, at(s), at(s) - right * side], axis=1)
        z = floor.height(xy.reshape(-1, 2), .00015).reshape(-1, 3)
        cross = 100. * (z[:, 0] - z[:, 2]) / (left + right)
        run = np.diff(z[:, 1]) * 100. / .05
        report[i] = dict(samples=len(s), supported=int(np.isfinite(z).all(axis=1).sum()),
                         center_support=int(np.isfinite(z[:, 1]).sum()),
                         peak_crossfall_pct=float(np.nanmax(abs(cross))),
                         peak_running_pct=float(np.nanmax(abs(run))))
    return report


def missing_stub(folder, floor, refs):
    source = refs["775338541"]
    line = sp.LineString(source["xy"])
    ends = [sp.Point(pt) for pt in line.coords]
    buildings = read(folder, "buildings")["buildings"]
    wall = min(buildings, key=lambda b: sp.Polygon(b["footprint_xy"]).distance(ends[-1]))
    face = sp.Polygon(wall["footprint_xy"])
    touches = [r["id"] for r in refs.values() if r["id"] != source["id"]
               and source["refs"][-1] in r["refs"]]
    points = sp.get_coordinates(sp.line_interpolate_point(line, np.linspace(0., line.length, 101)))
    h = floor.height(points, .0005)
    return dict(way=source["id"], tags=source["tags"], nodes=source["refs"],
                length_m=line.length, terminal_way_ids=touches,
                building=wall["id"], terminal_wall_distance_m=face.distance(ends[-1]),
                nearest_door_m=min(sp.Point(q["at"]).distance(ends[-1])
                                   for q in wall["approaches"] if q["kind"] == "door"),
                supported_centerline_samples=int(np.isfinite(h).sum()),
                observed_height_range_m=float(np.nanmax(h) - np.nanmin(h)),
                disposition="Unresolved wall stub. Preserve the already built middle landing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installed", help="Record set with the installed unmerged public flights")
    parser.add_argument("label", help="Matching native export label")
    args = parser.parse_args()
    folder = ROOT / "check" / args.label / "place_02"
    record_file = ROOT / "records" / args.installed / "place_02.frontage.json"
    record = json.loads(record_file.read_bytes())
    checked = read(folder, "frontage")
    assert all(record[key] == value for key, value in checked.items())
    assert read(folder, "record_hashes")[record_file.name] == fingerprint(record_file)
    provenance = record["info"]["walk_source"]
    original_file = ROOT / "logs" / provenance["recipe"]
    assert fingerprint(original_file) == provenance["sha256"]
    recipe = json.loads(original_file.read_bytes())
    extension = recipe["extension"]
    assert all(checked[key][-len(value):] == value for key, value in extension.items())
    raw = read(ROOT / "logs", "reference_nodes_02")
    manifest = next(r for r in read(ROOT / "records", "sources")
                    if r["source"] == "osm/SanFrancisco.osm.gz")
    assert raw["sha256"] == manifest["sha256"]
    refs = {r["id"]: r for r in raw["ways"]}
    before = extension["access_flights"]
    after = merge(before, np.asarray(extension["access_risers"]))
    assert len(after) == 3 and sum(v.get("shared_center", False) for v in after) == 2
    for row in after:
        for key in source_ways(row):
            assert refs[key]["tags"]["highway"] == "steps"
    rules = read(ROOT / "scripts/world-data/sources", "california-street-standards")
    standards = {k["id"]: k["metricValue"] for k in rules["entries"] if "metricValue" in k}
    floor, risers, metal = exported_floor(folder)
    checks = [flight_checks(row, floor, risers, metal, standards) for row in after]
    for field, row in zip(checks, after):
        assert len(field["existing_rail_offsets_m"]) == (4 if row.get("shared_center", False) else 2)
    proof = dict(baseline=args.label, installed=args.installed, record_sha256=fingerprint(record_file),
                 original_recipe_sha256=fingerprint(original_file), street_sha256=fingerprint(folder / "street.glb"),
                 source_ways=sorted(k for row in after for k in source_ways(row)),
                 flights_before=len(before), flights_after=len(after), floor_checks=checks,
                 route_checks=routes(folder, floor), unresolved_stub=missing_stub(folder, floor, refs))
    recipe["evidence"]["rail_merge"] = proof
    extension["access_flights"] = after
    target = ROOT / "logs" / f"stair-merged-{args.label}-02.json"
    target.write_text(json.dumps(recipe, indent=2, allow_nan=False) + "\n")
    report = ROOT / "logs" / f"stair-rail-audit-{args.label}-02.json"
    report.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    print("Merged recipe", target)
    print("Export checks", report)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()

"""Compare pinned pedestrian stair nodes against existing native exports.

The report is independent of the authoring pipeline. It never edits source,
records or a street export. Ground rise is a grid observation, not a proposed
tread height. Sampled walking coverage excludes private or terrain fallback.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import shapely as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bin"))
from level_sections import Grid
from swept_vehicle import load_glb_meshes, read


def fingerprint(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def walking_faces(folder):
    result = []
    for stem in ("street", "horizon"):
        for mesh in load_glb_meshes(folder / (stem + ".glb")).values():
            tag = mesh["tag"].removeprefix("halo_")
            if tag not in {"sidewalk", "plaza", "curb_ramp", "driveway_apron"}:
                continue
            tri = mesh["pos"][mesh["tris"]][:, :, :2]
            polys = sp.polygons(tri)
            result.extend(polys[sp.area(polys) > 1.e-8])
    return sp.STRtree(result)


def anchors(ways, source, corridors, folded, origin):
    # Link by OSM node identity. Prefer exact source endpoints over the
    # rounded local reference coordinates when constructing candidate points.
    linked = collections.defaultdict(list)
    for way in ways:
        key = way["id"]
        native = source.get(key)
        for i, node in enumerate(way["refs"]):
            xy = way["xy"][i]
            if xy is None:
                continue
            item = dict(way=key, highway=way["tags"]["highway"],
                        corridor_indices=corridors[key], folded_into=folded[key],
                    in_source=native is not None)
            if native is not None and i in (0, len(way["refs"]) - 1):
                candidate = np.asarray(native["points"][0 if i == 0 else -1])
                raw = origin + np.asarray(xy) * [1, -1]
                item.update(native_point=candidate.tolist(),
                            offset_m=round(float(np.linalg.norm(candidate - raw)), 6))
            linked[node].append(item)
    return linked


def audit(label, number, margin, manifest):
    site = f"place_{number:02}"
    folder = ROOT / "check" / label / site
    refpath = ROOT / "logs" / f"reference_nodes_{number:02}.json"
    ref = json.loads(refpath.read_bytes())
    if ref["sha256"] != manifest["sha256"]:
        raise ValueError(f"{site} reference hash does not match source manifest")
    meta = read(folder, "metadata")
    radius = meta["radius_m"]
    origin = np.asarray(meta["origin_game_xyz"])[::2]
    source = {v["id"]: v for v in read(folder, "source")["ways"]}
    network = read(folder, "network")["corridors"]
    links = collections.defaultdict(list)
    folded = collections.defaultdict(list)
    for i, corridor in enumerate(network):
        for key in corridor["source_way_ids"]:
            links[key].append(i)
        for key in corridor["sidewalk_evidence"]["folded_footway_ids"]:
            folded[key].append(i)
    linked = anchors(ref["ways"], source, links, folded, origin)
    selected = []
    incomplete = []
    for way in ref["ways"]:
        if way["tags"]["highway"] != "steps":
            continue
        if None in way["xy"] or len(way["xy"]) < 2:
            incomplete.append(way["id"])
            continue
        line = sp.LineString(way["xy"])
        distance = line.distance(sp.Point(0, 0))
        if distance <= radius + margin:
            selected.append((way, line, distance))

    contract = read(folder, "contract")["pedestrian_graph"]
    result = dict(site=site, radius_m=radius, halo_m=meta["halo_m"], margin_m=margin,
                  inputs={name: fingerprint(folder / name) for name in (
                      "network.json", "source.json", "contract.json", "metadata.json",
                      "elevation.json", "buildings.json", "street.glb", "horizon.glb")},
                  reference_sha256=fingerprint(refpath), incomplete_ways=incomplete,
                  source_stair_ids=[w["id"] for w in source.values() if w["stairway"]],
                  native_stairs=[i for i, c in enumerate(network) if c["stairway"]],
                  contract_stair_count=len(contract["stairways"]), flights=[])
    if not selected:
        return result

    grid = Grid(read(folder, "elevation"))
    walk = walking_faces(folder)
    buildings = read(folder, "buildings")["buildings"]
    footprints = np.array([sp.make_valid(sp.Polygon(b["footprint_xy"])) for b in buildings])
    for way, line, distance in selected:
        key = way["id"]
        game = np.asarray(way["xy"]) * [1, -1] + origin
        ends = []
        for i, node in enumerate(way["refs"]):
            neighbors = [row for row in linked[node] if row["way"] != key]
            matches = {tuple(row["native_point"]) for row in neighbors
                       if row.get("offset_m", 1.) < .072}
            if len(matches) == 1:
                game[i] = next(iter(matches))
            ends.append(dict(node=node, adjacent=neighbors,
                             snapped=len(matches) == 1, ambiguous=len(matches) > 1))
        elevations = grid.map(game) @ grid.raw
        delta = float(elevations[-1] - elevations[0])
        incline = way["tags"].get("incline")
        samples = sp.line_interpolate_point(line, np.linspace(0, line.length, 101))
        hit = np.unique(walk.query(samples, predicate="intersects")[0])
        nearest = np.asarray([sp.distance(a, walk.geometries[walk.nearest(a)]) for a in samples])
        # The nominal walk is an envelope check only. A missing width tag
        # establishes neither actual flight width nor clearance for cheeks.
        nominal = line.buffer(1.829 / 2, cap_style="flat")
        overlaps = sp.area(sp.intersection(footprints, nominal))
        blocked = {buildings[i]["id"]: round(float(overlaps[i]), 6)
                   for i in np.flatnonzero(overlaps > 1.e-6)}
        result["flights"].append(dict(
            id=key, tags=way["tags"], refs=way["refs"], xy_m=way["xy"],
            source_points_xz=game.round(6).tolist(), nodes=ends,
            in_source=key in source, corridor_indices=links[key],
            distance_m=round(distance, 4), in_core=distance <= radius,
            length_m=round(line.length, 4), grid_z_m=elevations.round(5).tolist(),
            grid_rise_m=round(delta, 5), below_minimum_riser=abs(delta) < .102,
            opposite_to_tag=(incline == "up" and delta < 0) or (incline == "down" and delta > 0),
            walk_hits_of_101=len(hit), max_distance_to_walk_m=round(float(nearest.max()), 5),
            endpoint_distances_to_walk_m=nearest[[0, -1]].round(5).tolist(),
            nearest_building_m=round(float(sp.distance(footprints, line).min()), 5),
            building_overlap_at_1_829m_width_m2=blocked))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites", nargs="*", type=int, default=range(1, 7))
    parser.add_argument("--margin", type=float, default=30.)
    args = parser.parse_args()
    manifest = next(r for r in read(ROOT / "records", "sources")
                    if r["source"] == "osm/SanFrancisco.osm.gz")
    sites = [audit(args.label, n, args.margin, manifest) for n in args.sites]
    out = ROOT / "logs" / f"stair-audit-{args.label}.json"
    out.write_text(json.dumps(dict(label=args.label, source=manifest, sites=sites),
                              indent=2, allow_nan=False) + "\n")
    for site in sites:
        print(site["site"], len(site["flights"]), "mapped stair segments,",
              site["contract_stair_count"], "contract stairways")
        for flight in site["flights"]:
            print(flight["id"], flight["grid_rise_m"], "m rise,",
                  flight["walk_hits_of_101"], "of 101 walk samples,",
                  flight["building_overlap_at_1_829m_width_m2"])
    print(out)

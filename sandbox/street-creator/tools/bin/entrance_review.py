"""Review isolated approaches against the exported surface, parcel and OSM records.

Use qa-py/bin/python -B bin/entrance_review.py LABEL --osm /path/to/SanFrancisco.osm.gz
to build the pinned local node and outline extract. Subsequent runs reuse it.
The output supplies evidence for existing review flags and never edits geometry.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import shapely as sp

from spatial import load_glb_meshes, root

OUT = root / "logs/entrance_review"
ACCESS = ("sidewalk", "driveway_apron", "plaza", "curb_ramp")
STREETS = ("gutter", "asphalt", "junction_pad", "bike_lane")
ROAD_KINDS = {"primary", "secondary", "tertiary", "residential", "unclassified"}
PATH_KINDS = {"footway", "path", "pedestrian", "service", "steps"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def extract(osm, folders, pin):
    """Keep local building outlines, access tags and gates omitted from highway-only QA."""
    if sha(osm) != pin["sha256"]:
        raise ValueError("OSM extract differs from the pinned source")
    tiles = {}
    for folder in folders:
        x, _, z = read(folder / "metadata.json")["origin_game_xyz"]
        frame = read(folder / "source.json")["frame"]
        tiles[folder.name] = dict(origin=[x, z], frame=frame, nodes={}, ways=[], tags={}, source=pin)
    fields = {"entrance", "access", "foot", "barrier", "gate", "pedestrian", "highway",
              "footway", "crossing", "locked", "door", "level", "layer", "building",
              "service", "width", "surface", "indoor", "bicycle", "name", "amenity",
              "landuse", "boundary", "tourism", "leisure"}
    with gzip.open(osm, "rb") as stream:
        doc = ET.iterparse(stream, events=("start", "end"))
        _, base = next(doc)
        for event, obj in doc:
            if event != "end":
                continue
            if obj.tag == "node":
                lat, lon = float(obj.get("lat")), float(obj.get("lon"))
                key = obj.get("id")
                for tile in tiles.values():
                    g, (x, z) = tile["frame"], tile["origin"]
                    a = (lon - g["center_lon"]) * g["m_per_deg_lon"] * g["scale"] - x
                    b = (lat - g["center_lat"]) * g["m_per_deg_lat"] * g["scale"] + z
                    if abs(a) < 240 and abs(b) < 240:
                        tile["nodes"][key] = [round(a, 3), round(b, 3)]
                        tags = {t.get("k"): t.get("v") for t in obj if t.tag == "tag" and t.get("k") in fields}
                        if tags:
                            tile["tags"][key] = tags
                base.clear()
            elif obj.tag == "way":
                tags = {t.get("k"): t.get("v") for t in obj if t.tag == "tag" and t.get("k") in fields}
                if set(tags) & {"barrier", "entrance", "access", "building", "foot",
                                "highway", "landuse", "leisure", "tourism"}:
                    refs = [t.get("ref") for t in obj if t.tag == "nd"]
                    for tile in tiles.values():
                        if any(n in tile["nodes"] for n in refs):
                            tile["ways"].append(dict(id=obj.get("id"), tags=tags, refs=refs))
                base.clear()
            elif obj.tag == "relation":
                break
    for name, tile in tiles.items():
        write(OUT / (name + ".osm.json"), tile)


def walk_graph(ways, tags, seeds, limit):
    """Observe shared nodes only. This test does not infer permission or gate operation."""
    points = {n: q for w in ways.values() for n, q in zip(w["refs"], w["xy"]) if q is not None}
    edges, roads = defaultdict(list), defaultdict(set)
    for key, way in ways.items():
        t = way["tags"]
        if t.get("foot", t.get("access")) in ("private", "no") or t.get("layer", "0") != "0":
            continue
        if t["highway"] in ROAD_KINDS:
            for node in way["refs"]:
                roads[node].add(key)
        elif t["highway"] in PATH_KINDS:
            for a, b in zip(way["refs"], way["refs"][1:]):
                if a not in points or b not in points:
                    continue
                length = math.dist(points[a], points[b])
                edges[a].append((b, key, length))
                edges[b].append((a, key, length))

    def search(start, radius):
        q = [(0., n) for n in ways[start]["refs"] if n in points and math.hypot(*points[n]) <= radius]
        best = {n: 0. for _, n in q}
        heapq.heapify(q)
        previous = {}
        while q:
            dist, node = heapq.heappop(q)
            if dist != best[node]:
                continue
            if node in roads:
                end = node
                path, via = [node], []
                while node in previous:
                    node, key = previous[node]
                    path.append(node)
                    via.append(key)
                path.reverse()
                via.reverse()
                gates = [dict(id=n, xy=points[n], tags=tags[n]) for n in path
                         if n in tags and "barrier" in tags[n]]
                first = next((n for n in path if math.hypot(*points[n]) > limit), None)
                return dict(seed_way=start, start_node=path[0], road_node=end,
                            road_way_ids=sorted(roads[end]), road_xy=points[end],
                            length_m=round(dist, 2), way_ids=list(dict.fromkeys(via)),
                            customer_way_ids=sorted({k for k in via if ways[k]["tags"].get("foot") == "customers"}),
                            max_radius_m=round(max(math.hypot(*points[n]) for n in path), 2),
                            first_outside_node=first, first_outside_xy=points.get(first), barriers=gates)
            for other, via, length in edges[node]:
                if math.hypot(*points[other]) > radius:
                    continue
                if dist + length < best.get(other, math.inf):
                    best[other] = dist + length
                    previous[other] = node, via
                    heapq.heappush(q, (dist + length, other))
        return None

    inside = [k for k in seeds if search(k, limit)]
    outside = search(seeds[0], math.inf)
    return dict(context_radius_m=limit, seeds_with_road_in_context=inside, mapped_route=outside)


def projected_surfaces(folder, report):
    data = load_glb_meshes(folder / "street.glb")
    data.update(load_glb_meshes(folder / "horizon.glb"))

    def shapes(tags):
        faces = np.concatenate([m["pos"][m["tris"]][:, :, :2] for m in data.values()
                                if m["tag"].removeprefix("halo_") in tags]).astype(float)
        tri = sp.polygons(faces)
        return tri[sp.area(tri) > 1e-8]

    walk = sp.union_all(shapes(ACCESS), grid_size=.00005)
    roads = shapes(STREETS)
    kerbs = shapes(("curb_top", "curb_top_red", "curb_ramp"))
    rt = sp.STRtree(roads)
    bordering = kerbs[sp.distance(kerbs, roads[rt.nearest(kerbs)]) <= .025]
    et = sp.STRtree(bordering)
    radius = report["radius"]
    parts = sp.get_parts(sp.buffer(sp.buffer(walk, .001, quad_segs=2), -radius - .001, quad_segs=6))
    edge = sp.distance(parts, bordering[et.nearest(parts)])
    road = sp.distance(parts, roads[rt.nearest(parts)])
    linked = (edge <= radius + .025) | (road <= radius + .025)
    tree = sp.STRtree(parts)
    for row in report["records"]:
        i = tree.nearest(sp.Point(row["end"]))
        if (i != row["component"] or round(parts[i].area, 3) != row["area_m2"]
                or round(edge[i], 4) != row["edge_gap_m"] or round(road[i], 4) != row["road_gap_m"]):
            raise ValueError(f"{folder.name} geometry disagrees with public_access for {row['id']}")
    return walk, parts, linked


def line_for(way, nodes):
    return sp.MultiLineString([(nodes[a], nodes[b]) for a, b in zip(way["refs"], way["refs"][1:])
                               if a in nodes and b in nodes])


def key(row):
    return row["id"], row["kind"], tuple(row["end"])


def review(folder, reports, raw, ref, parcels):
    name = folder.name
    meta = read(folder / "metadata.json")
    source = read(folder / "source.json")
    origin = [meta["origin_game_xyz"][i] for i in (0, 2)]
    if origin != raw["origin"] or origin != parcels["origin"] or raw["frame"] != source["frame"]:
        raise ValueError(f"{name} coordinate frame mismatch")
    low, full = reports
    if (low["radius"], full["radius"]) != (.35, .6095):
        raise ValueError("expected the two original public_access radii")
    old = {key(r): r for r in low["isolated"]}
    if set(old) != {key(r) for r in full["isolated"]}:
        raise ValueError(f"{name} differing isolation sets need separate review")
    walk, parts, linked = projected_surfaces(folder, full)
    connected = sp.union_all(parts[linked], grid_size=.00005)
    at_door = walk.buffer(.003, quad_segs=2)
    entries = read(folder / "entry_check.json")["connections"]
    fronts = read(folder / "frontage.json")["entrances"]
    walls = {b["id"]: sp.make_valid(sp.Polygon(b["footprint_xy"]))
             for b in read(folder / "buildings.json")["buildings"]}
    lots = parcels["parcels"]
    land = np.array([sp.make_valid(sp.Polygon(s["outline"])) for s in lots])
    lot_tree = sp.STRtree(land)
    nodes, tags = raw["nodes"], raw["tags"]
    raw_ways = {w["id"]: w for w in raw["ways"]}
    highway = {w["id"]: w for w in ref["ways"]}
    lines = {i: line_for(v, nodes) for i, v in raw_ways.items()}
    lines = {i: v for i, v in lines.items() if not v.is_empty}
    outlines = {i: sp.make_valid(sp.Polygon([nodes[n] for n in w["refs"]]))
                for i, w in raw_ways.items() if "building" in w["tags"] and len(w["refs"]) >= 4
                and w["refs"][0] == w["refs"][-1] and all(n in nodes for n in w["refs"])}
    by_component = defaultdict(list)
    for row in full["isolated"]:
        by_component[row["component"]].append(row)
    groups = []
    for component, rows in sorted(by_component.items()):
        area = parts[component]
        gap = sp.shortest_line(area, connected)
        if linked[component] or gap.is_empty:
            raise ValueError(f"{name} inconsistent isolated paving")
        blockers = [i for i, v in walls.items() if v.intersection(gap).length > .01]
        restrictions = {i: raw_ways[i]["tags"] for i, v in lines.items() if v.intersects(gap)
                        and set(raw_ways[i]["tags"]) & {"barrier", "tourism", "building"}}
        contact = {i: raw_ways[i]["tags"] for i, v in lines.items() if i in highway
                   and v.intersects(area) and raw_ways[i]["tags"].get("highway") in PATH_KINDS}
        customers = sorted(k for k, t in contact.items() if t.get("foot") == "customers")
        context = {i: raw_ways[i]["tags"] for i, v in lines.items() if v.distance(area) < .5
                   and "barrier" in raw_ways[i]["tags"]}
        group = dict(place=name, component=old[key(rows[0])]["component"],
                     full_width_component=component, area_m2=round(area.area, 3),
                     max_radius_m=round(float(np.linalg.norm(sp.get_coordinates(area), axis=1).max()), 3),
                     nearest_connected_paving_m=round(gap.length, 3),
                     straight_gap_xy=np.round(sp.get_coordinates(gap), 3).tolist(),
                     straight_gap_buildings=blockers, crossed_osm_outlines=restrictions,
                     adjacent_barriers=context, touching_osm_ways=contact, approaches=[])
        axes = []
        for row in rows:
            bid, end = row["id"], sp.Point(row["end"])
            entry, = [e for e in entries if (e["id"], e["kind"], tuple(e["axis"][-1])) == key(row)]
            if not any(f["axis"] == entry["axis"] and f["source"] == entry["source"] for f in fronts[bid]):
                raise ValueError(f"{name} missing frontage for {bid}")
            axis = sp.LineString(entry["axis"])
            axes.append(axis)
            envelope = axis.buffer(.6095, cap_style="flat", join_style="mitre")
            off = envelope.difference(at_door).area
            lot_ids = [lots[j]["lot"] for j in lot_tree.query(axis, predicate="intersects")
                       if envelope.difference(land[j]).area <= .002]
            nearby = sorted((v.distance(end), k) for k, v in lines.items()
                            if k in highway and raw_ways[k]["tags"].get("highway") in PATH_KINDS)
            nearest, way = nearby[0]
            other = [dict(kind=v["kind"], end=v["end"], connected=bool(linked[v["component"]]))
                     for v in full["records"] if v["id"] == bid and key(v) != key(row)]
            conflicts = {i: round(v.intersection(axis).length, 3) for i, v in outlines.items()
                         if v.intersection(axis).length > .1}
            mapped = [i for i, t in tags.items() if "entrance" in t and
                      math.dist(nodes[i], entry["axis"][0]) <= 2.]
            group["approaches"].append(dict(id=bid, kind=row["kind"], end=row["end"],
                source=entry["source"], at=entry["axis"][0], length_m=entry["length"],
                width_m=entry["width"], uncovered_envelope_m2=round(off, 5),
                lot_ids=lot_ids, nearest_way=way, nearest_way_m=round(nearest, 3),
                access_tags={k: v for k, v in raw_ways[way]["tags"].items() if k in ("foot", "access", "highway")},
                other_approaches=other, mapped_entrances_within_2m=mapped, osm_outline_overlap_m=conflicts,
                full_width_edge_gap_m=row["edge_gap_m"], full_width_road_gap_m=row["road_gap_m"]))
        approaches = group["approaches"]
        pair = (len(axes) == 2 and all(a["source"] == "shared_yard" for a in approaches)
                and np.array_equal(sp.get_coordinates(axes[0]), sp.get_coordinates(axes[-1])[::-1]))
        if pair:
            group["category"] = "shared_yard"
            shared = set(approaches[0]["lot_ids"]) & set(approaches[1]["lot_ids"])
            alternate = sorted(a["id"] for a in approaches if any(v["connected"] for v in a["other_approaches"]))
            if shared and blockers and alternate:
                summary = (f"Two doors share a {axes[0].length:.2f} m walk on lot {sorted(shared)[0]}. "
                           f"The direct line to connected paving crosses {', '.join(blockers)}. "
                           f"{', '.join(alternate)} has another street-linked approach. "
                           "No public route through the yard is established.")
            elif restrictions:
                summary = ("Two doors share a short walk. The direct line to street paving crosses "
                           "mapped building or venue outlines. Neither door has a separate confirmed "
                           "street link. A public connector is unverified.")
            else:
                summary = "Two doors share a walk. Street access and permission remain unverified."
        elif customers:
            group["category"] = "customer_network"
            graph = walk_graph(highway, tags, customers, meta["context_radius_m"])
            group["osm_graph"] = graph
            route = graph["mapped_route"]
            if route and not graph["seeds_with_road_in_context"] and route["first_outside_node"]:
                summary = (f"{len(rows)} doors reach the same paving. {len(customers)} overlapping "
                           "footways carry foot=customers. The mapped route to a road leaves the "
                           f"{meta['context_radius_m']:.0f} m context and passes {len(route['barriers'])} "
                           "mapped barriers. Public access is unverified.")
            else:
                summary = "The paving meets customer-designated footways. A public exit remains unverified."
        else:
            group["category"] = "unresolved"
            summary = "The approach has no demonstrated street connection. Check the local access records."
        group["summary"] = summary
        groups.append(group)
    return groups


def run(label, osm):
    folders = sorted((root / "check" / label).glob("place_??"))
    if not folders:
        raise ValueError("no tiles")
    reports = {f.name: read(root / "logs/public_access" / label / (f.name + ".json")) for f in folders}
    selected = [f for f in folders if any(r["isolated"] for r in reports[f.name])]
    pin = next(x for x in read(root / "records/sources.json") if x["source"] == "osm/SanFrancisco.osm.gz")
    OUT.mkdir(exist_ok=True)
    if osm:
        extract(osm, selected, pin)
    result = dict(label=label, schema=1, review_only=True, osm_source=pin, radii_m=[.35, .6095],
                  inputs_sha256={}, groups=[], tiles=[f.name for f in folders])
    for folder in folders:
        name = folder.name
        files = [root / "logs/public_access" / label / (name + ".json")]
        if folder in selected:
            raw = OUT / (name + ".osm.json")
            ref = root / "logs" / ("reference_nodes_" + name[-2:] + ".json")
            parcels = root / "records/parcel_view" / (name + ".json")
            obs, sample = read(raw), read(ref)
            if obs["source"] != pin or sample["sha256"] != pin["sha256"]:
                raise ValueError(f"{name} OSM source mismatch")
            files += [raw, ref, parcels, root / "records/sources.json"]
            files += [folder / x for x in ("metadata.json", "source.json", "entry_check.json",
                     "frontage.json", "buildings.json", "street.glb", "horizon.glb")]
            result["groups"].extend(review(folder, reports[name], obs, sample, read(parcels)))
        result["inputs_sha256"][name] = {str(p.relative_to(root)): sha(p) for p in files}
    result["approach_count"] = sum(len(g["approaches"]) for g in result["groups"])
    if result["approach_count"] != sum(len(r[1]["isolated"]) for r in reports.values()):
        raise ValueError("lost an approach")
    output = OUT / (label + ".json")
    write(output, result)
    print(output, result["approach_count"], "approaches", len(result["groups"]), "groups")
    for g in result["groups"]:
        print(g["place"], g["component"], g["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--osm", type=Path)
    args = parser.parse_args()
    if args.label in (".", "..") or Path(args.label).name != args.label:
        parser.error("use a single build label")
    run(args.label, args.osm)

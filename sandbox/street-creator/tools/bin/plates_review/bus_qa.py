"""Measure the bus transfer on emitted native pavement. No new geometry."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np
import shapely as sp

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "bin"), str(root / "pov/builder/scripts")]
from swept_vehicle import Street, unit, normal, footprints, swept, curve, length
from cpu_verifier import CpuTriGrid, load_glb_meshes

def vehicle():
    directory = Path(os.environ.get("EO_REPO_ROOT", root)) / "public/assets/vehicles/city-bus"
    data = (directory / "cityBus-lod0.glb").read_bytes()
    manifest = json.loads((directory / "city-bus.provenance.json").read_bytes())
    sha = hashlib.sha256(data).hexdigest()
    assert sha == manifest["outputs"]["/assets/vehicles/city-bus/cityBus-lod0.glb"]["sha256"]
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20+size])
    wheels = {n["name"]: n["translation"] for n in doc["nodes"]
              if n["name"] in ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR")}
    rear = wheels["Wheel_RL"][2]
    front = wheels["Wheel_FL"][2]
    assert wheels["Wheel_RR"][2] == rear and wheels["Wheel_FR"][2] == front
    def vertices(idx, parent):
        node = doc["nodes"][idx]
        assert "rotation" not in node and "scale" not in node
        mat = np.eye(4)
        if "matrix" in node:
            mat = np.array(node["matrix"]).reshape(4, 4).T
        else:
            mat[:3, 3] = node.get("translation", [0, 0, 0])
        mat = parent @ mat
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                acc = doc["accessors"][prim["attributes"]["POSITION"]]
                view = doc["bufferViews"][acc["bufferView"]]
                assert acc["componentType"] == 5126
                off = 28 + size + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                verts = np.ndarray((acc["count"], 3), np.float32, buffer=data, offset=off,
                                   strides=(view.get("byteStride", 12), 4))
                yield node["name"], verts @ mat[:3, :3].T + mat[:3, 3]
        for child in node.get("children", []):
            yield from vertices(child, mat)
    parts = [g for i in doc["scenes"][0]["nodes"] for g in vertices(i, np.eye(4))]
    points = np.vstack([v for _, v in parts])
    hull = sp.convex_hull(sp.multipoints(points[:, [2, 0]] - [rear, 0.]))
    outline = np.asarray(hull.exterior.coords)[:-1]
    tyres = np.vstack([v for name, v in parts if name.startswith("Tyre_")])
    front_tyres = np.vstack([v for name, v in parts if name in ('Tyre_FL','Tyre_FR')])
    rear_tyres = np.vstack([v for name, v in parts if name.startswith(('Tyre_Inner_', 'Tyre_Outer_'))])
    # The native traffic contact envelope is 12.2 m x 2.58 m. Model attachments
    # extend farther than that envelope, so also test the actual GLB silhouette.
    native = np.array([[6.1-rear, 1.29], [6.1-rear, -1.29],
                       [-6.1-rear, -1.29], [-6.1-rear, 1.29]])
    wheel = np.array([[0, np.max(rear_tyres[:,0])], [0, np.min(rear_tyres[:,0])],
                      [front-rear, np.max(front_tyres[:,0])],
                      [front-rear, np.min(front_tyres[:,0])]])
    return dict(sha256=sha, wheelbase=front-rear, rear_z=rear,
                body_extents=np.ptp(points, axis=0).tolist(),
                tyre_width=float(np.ptp(tyres[:,0]))), native, outline, wheel

def profile(street, lane):
    grid = CpuTriGrid()
    for m in load_glb_meshes(street.folder / "street.glb").values():
        if not m["tag"].startswith("marking"):
            grid.add_mesh(m["pos"], m["tris"], m["tag"])
    grid.finalize()
    coords = street.paths[lane["id"]]
    dz = np.asarray(lane["centerline_3d"])[:,1]
    distances = np.r_[0., np.cumsum(length(np.diff(coords, axis=0)))]
    sections = []
    samples = np.unique(np.r_[distances, np.linspace(0., distances[-1], max(7,math.ceil(distances[-1]/.2)+1))])
    for station in samples:
        i = min(len(coords)-2, np.searchsorted(distances,station,side="right")-1)
        tangent = unit(coords[i+1] - coords[i])
        side = normal(tangent)
        point = coords[i] + tangent*(station-distances[i])
        elevation = np.interp(station, distances, dz)
        section = sp.LineString([point - 15*side, point + 15*side])
        cuts = [g for g in sp.get_parts(street.road.intersection(section))
                if g.geom_type == "LineString" and g.distance(sp.Point(point)) < .0005]
        limits = [(np.asarray(g.coords)[[0,-1]]-point) @ side for g in cuts]
        intervals = [tuple(row) for row in limits]
        hits = grid.hits_at(*point)
        z, tag = hits[0] if hits else (None, None)
        sections.append(dict(xy=point.tolist(), normal_limits_m=intervals,
                             surface=tag, z_error_m=None if z is None else elevation-z-street.origin[1],
                             edge_distance_m=street.road.boundary.distance(sp.Point(point))))
    return sections

def union_sweep(points, tangents, shape):
    rect = footprints(points, tangents, shape)
    return sp.union_all(sp.convex_hull(sp.multipoints(np.concatenate((rect[:-1], rect[1:]), axis=1))))

def clearance(street, points, tangents, shape, road):
    occupied = union_sweep(points, tangents, shape)
    lost = occupied.difference(road)
    banks = {key: round(occupied.intersection(poly).area, 3)
             for key, poly in street.groups.items() if key not in ("asphalt", "junction_pad", "gutter")
             and occupied.intersection(poly).area > .0001}
    posts = [name for name, poly in street.posts.items() if occupied.intersects(poly)]
    return dict(unsupported_m2=round(lost.area, 3), obstruction_m2=banks, posts=posts,
                edge_clearance_m=round(occupied.distance(road.boundary), 4) if lost.is_empty else None)

def assess(street, p, d, native, outline, wheel):
    road = street.road
    tyre_tracks = footprints(p, d, wheel)
    wheel_contact = [sp.LineString(path).difference(road).length for path in tyre_tracks.transpose(1,0,2)]
    result = dict(native=clearance(street, p, d, native, road),
                  model=clearance(street, p, d, outline, road),
                  wheel_off_road_m=np.round(wheel_contact, 3).tolist())
    return result

def mouth_profile(street, link, incoming, width):
    q = street.paths[link["id"]]
    start = q[0]
    tangent = unit(q[1]-start)
    side = normal(tangent)
    location = street.paths[incoming["id"]][-1]
    distance = float((location - start) @ tangent)
    cross_sections = []
    for x in np.arange(math.ceil(distance*10)/10, .001, .1):
        point = start + x*tangent
        transect = sp.LineString([point - 10*side, point + 10*side])
        segments = []
        for g in sp.get_parts(transect.intersection(street.road)):
            if g.geom_type != "LineString" or g.length < .0001:
                continue
            edges = (np.asarray(g.coords)[[0,-1]] - point) @ side
            segments.append(sorted(edges))
        permitted = [a for a in segments if a[0] <= link["width_m"]/2 and a[1] >= -link["width_m"]/2]
        span = max((b-a for a,b in permitted), default=0.)
        cross_sections.append(dict(station_m=float(x), point=point.tolist(), span_m=span,
                                   available_intervals_m=segments))
    worst = min(cross_sections, key=lambda q: q["span_m"])
    constrained = [x for x in cross_sections if x["span_m"] < width]
    road = street.allowed.intersection(sp.box(*sp.MultiPoint([start,location]).buffer(12).bounds))
    feasible = road.buffer(-width/2, quad_segs=32)
    blocked = []
    for x in cross_sections:
        point = np.asarray(x["point"])
        road_band = sp.LineString([point - side*link["width_m"]/2, point + side*link["width_m"]/2])
        if not feasible.intersects(road_band):
            blocked.append(x["station_m"])
    return dict(worst=worst, below_bus_width_count=len(constrained),
                blocked_center_stations_m=blocked, all=cross_sections)

def sector_sweep(street, path, shape, start, stop):
    cumulative = np.r_[0., np.cumsum(length(np.diff(path, axis=0)))]
    stations = np.linspace(start,stop,max(2, math.ceil((stop-start)/.05)+1))
    points = np.column_stack([np.interp(stations,cumulative,path[:,i]) for i in range(2)])
    direction = unit(np.gradient(points, axis=0))
    return clearance(street,points,direction,shape,street.road)

def qa(label):
    street = Street(label, 3)
    truck, body, outline, wheels = vehicle()
    network = json.loads((street.folder / "network.json").read_bytes())
    ways = {c["id"]: c["source_way_ids"] for c in network["corridors"]}
    def lanes(way):
        return [l for l in street.lanes.values() if way in ways[l["corridor_id"]]
                and l["kind"] != "BikeOnly"]
    bus, = lanes("136822045")
    incoming, = lanes("28694998")
    before, = [a for a in street.arc if a["from_lane_id"] == incoming["id"]
               and a["to_lane_id"] == bus["id"] and a["legal"]]
    outputs = {lane["id"] for lane in lanes("247329532")}
    after = [a for a in street.arc if a["from_lane_id"] == bus["id"]
             and a["to_lane_id"] in outputs and a["legal"]]
    assert after
    report = dict(snapshot=str(street.folder.relative_to(root)), vehicle=truck,
                  link=profile(street, bus), routes=[])
    report['approach'] = mouth_profile(street, bus, incoming, 2.58)
    print('BOTTLENECK', report['approach']['worst'])
    print("VEHICLE", truck)
    for section in report["link"]:
        print("SECTION", np.round(section["xy"], 3), np.round(section["normal_limits_m"], 3),
              "center Z err", None if section["z_error_m"] is None else round(section["z_error_m"], 4), "nearest edge", round(section["edge_distance_m"], 3))
    for arc in after:
        destination = street.lanes[arc["to_lane_id"]]
        stages = [street.paths[incoming["id"]], street.local(before["points_3d"]),
                  street.paths[bus["id"]], street.local(arc["points_3d"]), street.paths[destination["id"]]]
        path = np.vstack(stages)
        path = path[np.r_[True, length(np.diff(path,axis=0)) > .0001]]
        cum = np.r_[0., np.cumsum(length(np.diff(path,axis=0)))]
        stations = np.linspace(0, cum[-1], math.ceil(cum[-1]/.05)+1)
        p = np.column_stack([np.interp(stations,cum,path[:,i]) for i in range(2)])
        d = unit(np.gradient(p, axis=0))
        k = np.abs(np.gradient(np.unwrap(np.arctan2(d[:,1],d[:,0])), stations))
        nominal = assess(street, p, d, body, outline, wheels)
        nominal["peak_required_steering_deg"] = float(np.degrees(np.arctan(k.max()*truck["wheelbase"])))
        item = dict(lane=destination["id"], nominal=nominal)
        bounds = np.cumsum([0.] + [float(length(np.diff(stage,axis=0)).sum()) for stage in stages])
        item['sectors'] = {key: sector_sweep(street,path,body,a,b) for key,a,b in zip(
            ['incoming','entry','link','exit','departure'],bounds[:-1],bounds[1:])}
        print('SECTORS', destination['id'], item['sectors'])
        print("NOMINAL", destination["id"], nominal)
        report["routes"].append(item)
    out = root / "logs/plates_review" / ("bus_" + label + ".json")
    out.write_text(json.dumps(report, indent=2))
    print("BUS_QA_COMPLETE", flush=True)

if __name__ == "__main__":
    qa(sys.argv[1])

"""Fit the four stationary fleet sedans to a fresh, CPU-verified street export.

Run from the sandbox with qa-py/bin/python -B bin/recheck_sedans.py LABEL [02 04 05 06].
The original survey supplies an intended lane and camera, never a certified new pose.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely as sp

from vehicle_inputs import ROOT, LOGS, digest, export, local_label, provenance, read
from vehicle_motion import DRIVE, WHEELS, Road, basis, checked_asset, fit, load_glb_meshes
from vehicle_check import framing, sedan_points
from cpu_verifier import CpuTriGrid

SITES = (2, 4, 5, 6)
SURFACES = ("street", "horizon", "props_proxy", "buildings_proxy")
EDGES = DRIVE | {"curb_top", "curb_top_red", "bike_lane", "marking_white",
                 "marking_yellow", "marking_crosswalk", "sidewalk", "median", "curb_ramp"}
SAFE_STANCE = {"sidewalk", "curb_ramp", "plaza", "asphalt", "junction_pad"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def survey(site):
    path = ROOT.parent / "street-walks" / "checks" / f"place_{site:02}.json"
    old = read(path)
    proof = old["proof"]
    source = LOGS / Path(proof["source_file"]).name
    if not source.is_file():
        previous = LOGS / "fit_source" / local_label(proof["label"]) / source.name
        require(digest(previous) == proof["source_sha256"], f"Changed proof: {previous}")
        prior = read(previous)
        source = LOGS / Path(prior["source_survey"]).name
        proof = {"source_sha256": prior["survey_sha256"]}
        old["origin"] = read(ROOT / "check/sixWalks" / f"place_{site:02}" / "metadata.json")["origin_game_xyz"]
    require(digest(source) == proof["source_sha256"], f"Changed survey: {source}")
    data = read(source)
    asset = data["vehicle"]
    require(asset["asset"] == old["asset"] and asset["sha256"] == old["sha256"], "Sedan mismatch")
    repo = Path(read(ROOT / "repo.local.json")["asset_root"])
    manifest = read((repo / asset["asset"]).parent / "fleet-v4.provenance.json")
    require(asset["sha256"] == manifest["bodies"]["sedan"]["lods"][0]["sha256"], "Unregistered LOD0")
    return data, source, np.array(old["origin"])


def lane_pose(folder, data, old_origin):
    origin = np.array(read(folder / "metadata.json")["origin_game_xyz"])
    shift = (old_origin - origin)[[0, 2, 1]] * [1, -1, 1]
    old = data["poses"][0]
    anchor = np.array(old["rear_axle_xyz"]) + shift
    old_heading = np.array(old["forward_xy"])
    ways = {w["id"]: w for w in read(folder / "source.json")["ways"]}
    corridors = {c["id"]: c for c in read(folder / "network.json")["corridors"]}
    lanes = read(folder / "contract.json")["traffic_graph"]["lanes"]
    candidates = []
    for lane in lanes:
        corridor = corridors[lane["corridor_id"]]
        if lane["kind"] not in ("Travel", "TunnelBore"):
            continue
        if data["way_id"] not in corridor["source_way_ids"]:
            continue
        if corridor["oneway"] == "Forward" and lane["direction"] != 1:
            continue
        if corridor["oneway"] == "Backward" and lane["direction"] != -1:
            continue
        points = (np.array(lane["centerline_3d"])[:, [0, 2]] - origin[[0, 2]]) * [1, -1]
        line = sp.LineString(points)
        station = line.project(sp.Point(anchor[:2]))
        xy = np.array(line.interpolate(station).coords[0])
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        idx = min(np.searchsorted(np.cumsum(lengths), station, side="right"), len(delta)-1)
        heading = delta[idx] / lengths[idx]
        if heading @ old_heading < .95:
            continue
        candidates.append((np.linalg.norm(xy - anchor[:2]), lane, corridor, line, station, xy, heading))
    require(candidates, f"No matching legal approach for way {data['way_id']}")
    distance, lane, corridor, line, station, xy, heading = min(candidates, key=lambda x: x[0])
    require(distance < 1.5, f"Replacement lane moved {distance:.2f} m from the survey")
    permitted = []
    for key in corridor["source_way_ids"]:
        way = ways[key]
        points = (np.array(way["points"]) - origin[[0, 2]]) * [1, -1]
        delta = np.diff(points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        near = np.linalg.norm((points[1:] + points[:-1]) / 2 - xy, axis=1)
        i = np.argmin(np.where(lengths > 1e-6, near, np.inf))
        alignment = delta[i] @ heading / lengths[i]
        if way["oneway"] == "Both" or (way["oneway"] == "Forward" and alignment > .8) or (
                way["oneway"] == "Backward" and alignment < -.8):
            permitted.append(key)
    require(permitted, f"Direction conflicts with OSM ways {corridor['source_way_ids']}")
    return origin, shift, lane, line, station, xy, heading, permitted


class Pavement(Road):
    """The same fitting grid as the moving sedan, including the passage halo."""
    def __init__(self, surfaces):
        faces = np.concatenate([tri for name, tri in surfaces.items()
                                if name.split("_", 1)[-1] in DRIVE])
        edge = faces[:, 1:] - faces[:, :1]
        keep = abs(np.linalg.det(edge[:, :, :2])) > 1e-9
        self.first = faces[keep, 0]
        self.inverse = np.linalg.inv(edge[keep, :, :2])
        self.slope = edge[keep, :, 2]
        self.index = sp.STRtree(sp.polygons(faces[keep, :, :2]))


def load_surfaces(folder, xy, eye):
    low = np.minimum(xy, eye[:2]) - 7
    high = np.maximum(xy, eye[:2]) + 7
    surfaces = {}
    grid = CpuTriGrid()
    for kind in SURFACES:
        for name, mesh in load_glb_meshes(folder / f"{kind}.glb").items():
            tri = mesh["pos"][mesh["tris"]]
            valid = ((tri[:, :, :2].max(1) >= low) & (tri[:, :, :2].min(1) <= high)).all(1)
            if not valid.any():
                continue
            surfaces[name] = tri[valid]
            if kind in ("street", "horizon") and "marking" not in name:
                grid.add_mesh(mesh["pos"], mesh["tris"][valid], name)
    grid.finalize()
    return surfaces, grid


def check_contacts(asset, xy, heading, road, grid):
    pivots, rear, tyres = checked_asset(asset)
    axle, grade, gaps, travel = fit(road, xy[None, :], heading[None, :], np.zeros(1),
                                   np.zeros(1), pivots, rear, tyres, static=True)
    rot = basis(heading[None, :], grade)[0]
    axle, travel = axle[0], travel[0]
    contacts = {}
    for name, wheel, band, lift in zip(WHEELS, pivots, tyres, travel):
        world = (band + wheel - rear) @ rot.T + axle + [0, 0, lift]
        diffs = world[:, 2] - road.heights(world[:, :2])
        point = world[np.argmin(diffs)]
        hits = grid.hits_at(*point[:2], z_ceil=point[2]+.10)
        require(hits and hits[0][1].split("_", 1)[-1] in DRIVE, f"{name}: no road at {point}")
        gap = point[2] - hits[0][0]
        require(abs(gap) < .0001 and abs(diffs.min()) < .0001, f"{name}: tread gap {gap}")
        contacts[name] = dict(gap_m=float(gap), point_xyz=point.tolist(), surface=hits[0][1],
                              vertices=len(band), suspension_m=float(lift))
    # Distinguish each pack from the chassis even on a perfectly flat road.
    parts = sedan_points(asset, [1, 2, 3, 4])
    body = np.vstack([(v-rear) @ rot.T + axle for v, wheel in parts if not wheel])
    packs = [(v-rear) @ rot.T + axle + [0, 0, travel[wheel-1]] for v, wheel in parts if wheel]
    vertices = np.vstack([body, *packs])
    clearance = float(np.min(body[:, 2] - road.heights(body[:, :2])))
    require(clearance > .05, f"Underbody clearance is {clearance:.3f} m")
    pose = dict(rear_axle_xyz=axle.tolist(), forward_xy=heading.tolist(), grade_xy=grade[0].tolist(),
                suspension_m=travel.tolist(), steering_deg=0., rear_roll_deg=0.)
    return pose, vertices, contacts, clearance


def clearances(vertices, surfaces, lane, line, station, heading):
    xy = vertices[:, :2]
    hull = sp.convex_hull(sp.multipoints(xy))
    along = (xy - np.array(line.interpolate(station).coords[0])) @ heading + station
    require(0 < along.min() and along.max() < line.length, "Vehicle extends outside its lane segment")
    lateral = sp.distance(sp.points(xy), line)
    margin = lane["width_m"] / 2 - lateral.max()
    require(margin > .05, f"Lane margin including mirrors is {margin:.3f} m")
    edges, roads = {}, []
    for name, tri in surfaces.items():
        tag = name.split("_", 1)[-1]
        near = np.linalg.norm(tri[:, :, :2].mean(1) - np.array(hull.centroid.coords[0]), axis=1) < 20
        projected = tri[near, :, :2]
        if tag in EDGES:
            polys = sp.polygons(projected)
            polys = polys[sp.area(polys) > 1e-8]
            if not len(polys):
                continue
            edge = sp.union_all(polys, grid_size=.00001)
            overlap = hull.intersection(edge).area
            edges[name] = dict(clearance_m=float(hull.distance(edge)), overlap_m2=float(overlap))
            if tag in DRIVE:
                roads.append(edge)
            elif overlap > 1e-6:
                raise ValueError(f"Vehicle overlaps {name} by {overlap:.6f} m^2")
        elif "marking" not in tag:
            # Reject enclosing-box intrusion by solid proxies, including vertical faces.
            low = tri.min(1)
            high = tri.max(1)
            bounds = np.array(hull.bounds).reshape(2, 2)
            near = ((low[:, :2] <= bounds[1]) & (high[:, :2] >= bounds[0])).all(1)
            nearby = near & (low[:, 2] < vertices[:, 2].max()) & (high[:, 2] > vertices[:, 2].min())
            if nearby.any():
                faces = sp.convex_hull(sp.polygons(tri[nearby, :, :2]))
                require(not sp.intersects(hull, faces).any(), f"Vehicle obstructed by {name}")
    road = sp.union_all(roads).buffer(.00055, join_style="mitre")
    require(road.covers(hull), f"Body escapes paved area by {hull.difference(road).area:.6f} m^2")
    return hull, edges, float(margin), [float(along.min()), float(along.max())]


def check_camera(cam, shift, axle, heading, vertices, surfaces, grid):
    eye = np.array(cam["eye_xyz"]) + shift
    floor = grid.hits_at(*eye[:2], z_ceil=eye[2]-.1)
    require(floor and floor[0][1].split("_", 1)[-1] in SAFE_STANCE, f"Camera floor: {floor[:2]}")
    for offset in ((.12, 0), (-.12, 0), (0, .12), (0, -.12)):
        step = grid.hits_at(*(eye[:2] + offset), z_ceil=eye[2]-.1)
        require(step and step[0][1].split("_", 1)[-1] in SAFE_STANCE and
                abs(step[0][0] - floor[0][0]) < .05, f"Camera stance crosses an edge: {step[:2]}")
    eye[2] = floor[0][0] + cam["standing_height_m"]
    aim = np.array(cam["target_xyz"]) + shift
    aim[2] += eye[2] - cam["eye_xyz"][2] - shift[2]
    forward = (aim - eye) / np.linalg.norm(aim - eye)
    bound = framing(vertices, eye, forward, cam["lens_mm"])
    # Test nine independent lines of sight against all exported surface and obstacle triangles.
    tri = np.concatenate(list(surfaces.values()))
    edges = tri[:, 1:] - tri[:, :1]
    ray_origin = eye - tri[:, 0]
    cross = np.cross(ray_origin, edges[:, 0])
    lateral = np.array([heading[1], -heading[0]])
    for dx in (-.8, 0., .8):
        for dz in (.4, .8, 1.1):
            target = np.r_[axle[:2] + 1.5*heading + dx*lateral, axle[2] - .34 + dz]
            ray = target - eye
            plane = np.cross(ray, edges[:, 1])
            det = np.einsum("ij,ij->i", edges[:, 0], plane)
            good = np.abs(det) > 1e-10
            inv = np.divide(1, det, out=np.zeros_like(det), where=good)
            u = np.einsum("ij,ij->i", ray_origin, plane) * inv
            v = (cross @ ray) * inv
            t = np.einsum("ij,ij->i", edges[:, 1], cross) * inv
            blocked = good & (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 0) & (t < 1)
            if blocked.any():
                raise ValueError(f"Camera obstructed at {eye + ray * t[blocked].min()}")
    return dict(eye_xyz=eye.tolist(), forward_xyz=forward.tolist(), lens_mm=cam["lens_mm"]), dict(
        ground=floor[0][1], eye_height_m=cam["standing_height_m"], max_ndc=bound, sightlines=9)


def recheck(label, site, replay=False):
    folder = export(label, site)
    data, survey_file, old_origin = survey(site)
    origin, shift, lane, line, station, xy, heading, permitted = lane_pose(folder, data, old_origin)
    surfaces, grid = load_surfaces(folder, xy, np.array(data["camera"]["eye_xyz"]) + shift)
    asset = data["vehicle"]
    pose, vertices, contacts, clearance = check_contacts(asset, xy, heading, Pavement(surfaces), grid)
    hull, edges, margin, extent = clearances(vertices, surfaces, lane, line, station, heading)
    camera, camera_check = check_camera(data["camera"], shift, np.array(pose["rear_axle_xyz"]),
                                        heading, vertices, surfaces, grid)
    roof = None
    if lane["kind"] == "TunnelBore":
        openings = read(folder / "buildings.json")["building_passages"]
        passage = next(p for p in openings if lane["way_id"] in p["source_way_ids"])
        require(sp.Polygon(passage["footprint_xy"]).contains(hull), "Body leaves covered road")
        roof = float(passage["soffit_y"] - vertices[:, 2].max())
        require(roof > 3., f"Insufficient headroom: {roof:.3f} m")
    report = dict(label=label, source_survey=survey_file.name, survey_sha256=digest(survey_file),
                  vehicle=asset, lane_id=lane["id"], lane_kind=lane["kind"], source_ways=permitted,
                  lane_width_m=lane["width_m"], station_m=station, station_extent_m=extent,
                  including_mirrors_margin_m=margin, headroom_m=roof, underbody_clearance_m=clearance,
                  poses=[pose], contacts=contacts,
                  camera=camera, camera_check=camera_check, surface_distances=edges,
                  inputs={name: digest(folder / name) for name in [
                      "street.glb", "horizon.glb", "props_proxy.glb", "buildings_proxy.glb",
                      "source.json", "contract.json", "metadata.json", "network.json",
                      "camera_path.json", "buildings.json", "cpu_verify.json"]})
    output = LOGS / "fit_source" / label
    if not replay:
        output.mkdir(parents=True, exist_ok=True)
    source = output / f"{folder.name}_vehicle-scale.json"
    source_data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if replay:
        require(source.read_bytes() == source_data, f"Measured results differ from {source}")
    else:
        source.write_bytes(source_data)
    proof = provenance(folder, source)
    proof["surface_distances"] = edges
    if any(c["surface"].startswith("halo_") for c in contacts.values()):
        proof.update(horizon_sha256=report["inputs"]["horizon.glb"], requires_horizon=True)
    check = dict(version=1, origin=origin.tolist(), body="sedan", asset=asset["asset"],
                 sha256=asset["sha256"], wheelbase_m=asset["wheelbase_m"], frame=0, poses=[pose],
                 proof=proof, **camera)
    dest = output / f"{folder.name}.json"
    sidecar = (json.dumps(check, indent=2, allow_nan=False) + "\n").encode()
    if replay:
        require(dest.read_bytes() == sidecar, f"Sidecar differs from {dest}")
    else:
        dest.write_bytes(sidecar)
    print("REPLAY" if replay else "FIT", dest, f"lane margin {margin:.3f} m, underbody {clearance:.3f} m, max tread gap {max(abs(c['gap_m']) for c in contacts.values()):.6f} m, "
          f"max NDC {camera_check['max_ndc']:.3f}, halo {proof.get('requires_horizon', False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Repeat the fit and compare both files without writing")
    parser.add_argument("label", type=local_label)
    parser.add_argument("sites", type=int, nargs="*")
    args = parser.parse_args()
    sites = args.sites or SITES
    if not set(sites) <= set(SITES):
        parser.error("Expected one or more of 02 04 05 06")
    for site in sites:
        recheck(args.label, site, args.replay)


if __name__ == "__main__":
    main()

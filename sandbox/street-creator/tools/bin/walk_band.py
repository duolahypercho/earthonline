"""Validate the physical walking band and the caps of raised splitter islands."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import shapely as sp

from spatial import load_glb_meshes

ROOT = Path(__file__).resolve().parents[1]


def crosswalk(camera, contract, local):
    # Project only between the curb faces. Ramp cheeks and the turn onto
    # the sidewalk use a separate, 72 cm wide mesh contact check.
    feet = np.asarray([f["foot_xyz"][:2] for f in camera["frames"]], np.float64)
    times = camera["walk_events_s"]
    t = np.arange(len(feet)) / camera["fps"]
    during = (t >= times["crosswalk_start_s"]) & (t <= times["crosswalk_end_s"])
    best = None
    for cw in contract["pedestrian_graph"]["crosswalks"]:
        if cw["level_id"]:
            continue
        a, b = local(cw["center_line"])
        length = np.linalg.norm(b-a)
        axis = (b-a)/length
        delta = feet-a
        s = delta @ axis
        side = delta @ np.array([-axis[1], axis[0]])
        stations = np.flatnonzero(during & (s>=0.) & (s<=length))
        if len(stations)<2:
            continue
        walked = np.ptp(s[stations])
        # Do not let a second crossing at right angles claim the walk.
        if walked < length-0.12:
            continue
        margin = cw["width_m"] / 2. - np.abs(side[stations])
        score = float(margin.min())
        if best is None or score > best["edge_distance_m"]:
            best = dict(crosswalk=str(cw["id"]), frames=len(stations),
                        edge_distance_m=score,
                        narrowest_frame=int(stations[np.argmin(margin)]),
                        width_m=cw["width_m"], length_m=float(length))
    if best is None:
        raise ValueError("No full crossing between the recorded ramp events")
    return best


def caps(folder, layout, local):
    islands = [sp.Polygon(local(ring)) for j in layout["junctions"] if j["level_id"]==0
               for ring in j["splitter_islands"]]
    if not islands:
        return []
    faces = []
    for name in ["street.glb", "horizon.glb"]:
        for mesh in load_glb_meshes(folder/name).values():
            tag = mesh["tag"].removeprefix("halo_")
            if tag in {"median", "curb_ramp"}:
                faces.extend(sp.polygons(mesh["pos"][mesh["tris"], :2]))
    # Tile cuts and the game-to-GLB transform are quantized separately.
    # The 2 mm interior erodes only their seam. Never bridge a missing top.
    covered = sp.union_all(faces, grid_size=0.0001).buffer(.002)
    out = []
    for island in islands:
        body = island.buffer(-.002)
        missing = body.difference(covered)
        out.append(dict(center=list(island.centroid.coords[0]), area_m2=island.area,
                        missing_m2=missing.area, intact=missing.area<1.e-6))
    return out


def check(folder):
    read = lambda stem: json.loads((folder / (stem+".json")).read_bytes())
    x,_,z = read("metadata")["origin_game_xyz"]
    def local(points):
        return (np.asarray(points) - [x,z]) * [1.,-1.]
    crossing = crosswalk(read("camera_path"), read("contract"), local)
    islands = caps(folder, read("layout"), local)
    bad = [v for v in islands if not v["intact"]]
    enough = crossing["edge_distance_m"] >= 0.30
    data = dict(passed=enough and not bad, crossing=crossing, islands=islands)
    (folder/"walk_band.json").write_text(json.dumps(data, indent=2)+"\n")
    print(folder.name, "band margin", round(crossing["edge_distance_m"],4),
          "at frame", crossing["narrowest_frame"], "islands",len(islands),
          "missing", [(np.round(b['center'],3).tolist(), round(b['missing_m2'], 4)) for b in bad],
          "PASS" if data["passed"] else "FAIL")
    return data["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites",nargs="*",type=int)
    args=parser.parse_args()
    root = ROOT/"check"/args.label
    sites = args.sites or range(1,7)
    sys.exit(not all([check(root/f"place_{i:02}") for i in sites]))

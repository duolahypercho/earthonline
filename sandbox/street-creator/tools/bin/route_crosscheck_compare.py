"""Measure changed curves against actual exported triangles and contract metadata."""
import sys
from collections import Counter

import numpy as np
import shapely as sp

from route_crosscheck import ROAD, OBSTACLE, EPS, read, root, supports


def bend(points):
    """Minimum circumradius along the chain, including the two lane tangents."""
    start, end = points[:-2], points[2:]
    a, b = points[1:-1] - start, end - points[1:-1]
    cross = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
    length = lambda p: np.linalg.norm(p, axis=1)
    valid = (cross > 1e-6) & (length(a) * length(b) > 1e-7)
    if not valid.any():
        return float("inf")
    radii = ((length(a)*length(b)*length(end-start))[valid] / (2*cross[valid]))
    return float(radii.min())


def compare(before, after):
    old_contract = read(before, "contract")
    new_contract = read(after, "contract")
    old = old_contract["traffic_graph"]
    new = new_contract["traffic_graph"]
    origin = np.asarray(read(after, "metadata")["origin_game_xyz"])
    same_map = read(after, "network") == read(before, "network")
    local = lambda pts: (np.asarray(pts) - origin)[:, [0, 2]] * [1., -1.]
    lanes = {l["id"]: l for l in new["lanes"]}
    a0 = {a["id"]: a for a in old["turn_arcs"]}
    a1 = {a["id"]: a for a in new["turn_arcs"]}
    const = lambda arc: {k:v for k,v in arc.items() if k not in ("points_3d", "yields_to_crosswalks", "yields_to_crossbikes")}
    shared = a0.keys() & a1.keys()
    changes = {k for k in shared if a0[k]["points_3d"] != a1[k]["points_3d"]}
    unchanged = {k for k in shared if const(a0[k]) == const(a1[k])}
    print(after.name, "network",same_map, "lanes",old["lanes"] == new["lanes"],
          "phases",old_contract["signal_plans"] == new_contract["signal_plans"],
          "old,new,same attributes,changed",len(a0),len(a1),len(unchanged),len(changes))
    s = supports(after)
    road = sp.buffer(sp.union_all([v for k,v in s.items() if k in ROAD]), EPS)
    blockers = sp.union_all([v for k,v in s.items() if k in OBSTACLE])
    road = road.difference(sp.buffer(blockers, -EPS))
    # Independent measure of vehicle clearance. A shared-edge pinhole is
    # reported as a support gap above, while curb distance uses full shapes.
    physical = sp.buffer(sp.buffer(road,0.001),-0.001).difference(blockers)
    for k in sorted(changes):
        a, b = a0[k], a1[k]
        if not b["legal"]: continue
        f = lanes[b["from_lane_id"]]
        t = lanes[b["to_lane_id"]]
        l0 = local(f["centerline_3d"])
        l1 = local(t["centerline_3d"])
        q0, q1 = local(a["points_3d"]), local(b["points_3d"])
        if np.min(np.linalg.norm(q1, axis=1)) > 125: continue
        before_path, after_path = sp.LineString(q0), sp.LineString(q1)
        dev = lambda q: bend(np.vstack((l0[-2], q, l1[1])))
        print(" ", k, f["kind"], b["movement"], "gap",round(before_path.difference(road).length,3), "->",
              round(after_path.difference(road).length,3),"clearance",round(after_path.distance(physical.boundary),3),
              "radius",round(dev(q0),2),"->",round(dev(q1),2),
              "length",round(before_path.length,2),"->",round(after_path.length,2))


if __name__ == "__main__":
    for site in sorted((root/"check"/sys.argv[1]).glob("place_*")):
        before = root/"check"/("portal5" if site.name=="place_04" else "finalSix")/site.name
        compare(before,site)

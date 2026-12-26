"""Independent screen-space ground and contract movement audit.

Run ../qa-py/bin/python -B ../bin/route_crosscheck.py finalSix
No dependence on the existing network or rail proof. Lengths are planar metres.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely as sp

from spatial import root, load_glb_meshes

ROAD = {"asphalt", "gutter", "junction_pad", "bike_lane", "parking_lot", "driveway_apron"}
OBSTACLE = {"sidewalk", "curb_top", "curb_top_red", "curb_ramp", "median", "verge", "park", "plaza"}
DIRECTION = {"Forward": 1, "Reverse": -1}
EPS = 0.00005
def clip_line(points, radius):
    """Chainages are preserved in the travel direction of the 3-D contract."""
    line = sp.LineString(points[:, :2])
    return sp.intersection(line, sp.Point(0., 0.).buffer(radius, quad_segs=256))

def read(path,key):
    return json.loads((path/(key+".json")).read_text())

def supports(path):
    tagged = defaultdict(list)
    for stem in ("street","horizon"):
        meshes=load_glb_meshes(path/(stem+".glb"))
        for m in meshes.values():
            tag=m["tag"].removeprefix("halo_")
            if tag not in ROAD | OBSTACLE:
                continue
            triangles=m["pos"][m["tris"]]
            # Skip degenerate projected triangles, including vertical walls.
            polygons=sp.polygons(triangles[:,:,0:2])
            valid=sp.area(polygons)>1e-10
            tagged[tag].extend(polygons[valid])
    return {key:sp.union_all(polys) for key,polys in tagged.items()}

def check(path):
    data=read(path,"metadata")
    origin=np.asarray(data["origin_game_xyz"])
    radius=data["radius_m"]
    halo=data["context_radius_m"]
    net=read(path,"network")
    graph=read(path,"contract")["traffic_graph"]
    by_id={c["id"]:c for c in net["corridors"]}
    lanes={l["id"]:l for l in graph["lanes"]}
    surface=supports(path)
    local=lambda xyz:(np.asarray(xyz)-origin)[:,[0,2,1]]*[1.,-1.,1.]
    road=sp.union_all([v for tag,v in surface.items() if tag in ROAD])
    # Only numerical shared-edge tolerance, with no change to original GLBs.
    road=sp.buffer(road,EPS)
    blockers=sp.union_all([v for tag,v in surface.items() if tag in OBSTACLE])
    road=sp.difference(road,sp.buffer(blockers,-EPS))
    flags=defaultdict(Counter)
    problems=[]
    def trace(key,points,info):
        bare=sp.difference(points,road)
        length=sp.length(bare)
        flags[key]["total"]+=sp.length(points)
        flags[key]["unserved"]+=length
        if length<.01:
            return
        blocked={tag:round(sp.length(sp.intersection(bare,poly)),4) for tag,poly in surface.items()
                 if tag in OBSTACLE and sp.length(sp.intersection(bare,poly))>.005}
        flags[key]["paths"]+=1
        flags[key].update(blocked)
        longest=max(sp.get_parts(bare),key=lambda line:line.length)
        problems.append(dict(info,type=key,length=round(length,4),under=blocked,
                             xy=np.round(np.asarray(longest.coords)[[0,-1]],4).tolist()))
    directed=Counter()
    transitions=Counter()
    legal_pairs={(a["from_lane_id"],a["to_lane_id"]) for a in graph["turn_arcs"] if a["legal"]}
    for t in graph["tapers"]:
        src=t["from_lane_id"]
        dest=t["to_lane_ids"]
        transitions[t["kind"]]+=1
        missing=src not in lanes or any(d not in lanes for d in dest)
        if t["kind"]=="Split1To2":
            missing |= len(dest)!=2 or any((src,d) not in legal_pairs for d in dest)
        if t["kind"]=="Drop2To1":
            missing |= not any(m["dropping_lane_id"]==src and m["continuing_lane_id"] in dest for m in graph["merges"])
        if missing:
            problems.append(dict(type="taper",id=src,length=0,kind=t["kind"],name="unjoined"))
    for lane in lanes.values():
        corridor=by_id[lane["corridor_id"]]
        if lane["level_id"]!=0:continue
        pts=local(lane["centerline_3d"])
        if len(pts)<2:continue
        shape=clip_line(pts,radius)
        if not shape.length:continue
        info=dict(id=lane["id"],way=lane["way_id"],name=corridor["name"],kind=lane["kind"])
        trace("lane",shape,info)
        if lane["kind"] in ("BikeOnly","TwoWayLeftTurn"):continue
        center=np.asarray(corridor["points"])-origin[[0,2]]
        center[:,1]*=-1.
        ref=sp.LineString(center)
        support_s=sp.line_locate_point(ref,sp.points(pts[:,:2]))
        signed=(support_s[-1]-support_s[0])*lane["direction"]
        if signed<-.05:
            problems.append(dict(info,type="orientation",length=round(signed,3)))
        expected=DIRECTION.get(corridor["oneway"])
        if expected and expected!=lane["direction"]:
            problems.append(dict(info,type="oneway",length=0))
        directed[corridor["oneway"]]+=1
    legal=Counter()
    touch=[]
    for arc in graph["turn_arcs"]:
        if not arc["legal"]:continue
        a,b=lanes[arc["from_lane_id"]],lanes[arc["to_lane_id"]]
        if a["level_id"]!=b["level_id"] or ("BikeOnly" in (a["kind"],b["kind"]) and a["kind"]!=b["kind"]):
            problems.append(dict(type="conflict",id=arc["id"],length=0,kind="level or mode",name=arc["movement"]))
        if a["level_id"]!=0 or b["level_id"]!=0:continue
        points=local(arc["points_3d"])
        shape=clip_line(points,radius)
        if not shape.length:continue
        kind="bike" if "BikeOnly" in (a["kind"],b["kind"]) else "bus" if "BusOnly" in (a["kind"],b["kind"]) else "motor"
        ca,cb=by_id[a["corridor_id"]],by_id[b["corridor_id"]]
        info=dict(id=arc["id"],way=[a["way_id"],b["way_id"]],name=[ca["name"],cb["name"]],
                  kind=kind,movement=arc["movement"],junction=arc["junction_id"])
        trace("arc",shape,info)
        legal[kind]+=1
        end_a=local(a["centerline_3d"])[-1]
        start_b=local(b["centerline_3d"])[0]
        dev=max(np.linalg.norm(points[0]-end_a),np.linalg.norm(points[-1]-start_b))
        if dev>.001:touch.append((arc["id"],round(dev,5)))
    return dict(flags={k:dict(v) for k,v in flags.items()},direction=directed,legal=legal,
                disconnected=touch,transitions=transitions,problems=problems)

if __name__=="__main__":
    for path in sorted((root/"check"/sys.argv[1]).glob("place_*")):
        print(json.dumps({path.name:check(path)},separators=(",",":")))

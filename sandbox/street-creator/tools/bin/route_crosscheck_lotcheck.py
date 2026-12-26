"""Recheck the mapped parking loop against street and lot triangles and the directed graph."""
from pathlib import Path
import sys,json
import numpy as np
import shapely as sp
from swept_vehicle import root,read,Street,RM,footprints,swept,length,normal,unit
from route_crosscheck_reversal import candidates,path


def check(label):
    x=Street(label,4)
    raw=json.loads((root/"records/parkingLoop/place_04.aisles.json").read_text())["aisles"][0]
    ids=[raw["from_way"],raw["way_id"],raw["to_way"]]
    net=read(x.folder,"network")
    src=read(x.folder,"source")
    cids={q["id"] for q in net["corridors"] if raw["way_id"] in q["source_way_ids"]}
    print("source",len(src["ways"]),"corridors",cids)
    axis=sp.LineString((np.array(raw["points"])-x.origin[[0,2]])*[1,-1])
    road=x.road
    parking=x.groups["parking_lot"]
    if "driveway_apron" in x.groups:parking=parking.union(x.groups["driveway_apron"])
    access=road.union(parking)
    for tag in ["median","curb_top","curb_top_red","sidewalk","curb_ramp","verge","plaza"]:
        if tag in x.groups:access=access.difference(x.groups[tag])
    access=access.difference(sp.union_all(list(x.posts.values())))
    failure=axis.difference(access)
    print("Length",axis.length,"road",axis.intersection(road).length,"parking",axis.intersection(parking).length,
          "overlap",axis.intersection(road.intersection(parking)).length,"unsupported",failure.length)
    print("outside",[(np.round(np.asarray(j.coords),3).tolist())for j in sp.get_parts(failure) if j.length>.001][:8])
    graph=read(x.folder,"contract")["traffic_graph"]
    arcs=[a for a in graph["turn_arcs"] if a["legal"] and any(x.lanes[a[t]]["way_id"] in ids for t in ("from_lane_id","to_lane_id"))]
    print("arcs",[(x.lanes[a["from_lane_id"]]["way_id"],x.lanes[a["to_lane_id"]]["way_id"],a["movement"])for a in arcs])
    for l in x.lanes.values():
        if l["way_id"]!=raw["way_id"]:continue
        p=x.paths[l["id"]]
        print("lane",l["id"],l["direction"],l["width_m"],len(p),"axis distance",sp.LineString(p).difference(access).length,"path",np.round(p[:4],3).tolist())
    assert all(l["direction"]==1 for l in x.lanes.values() if l["way_id"]==raw["way_id"])
    print("DONE")


if __name__=="__main__":check(sys.argv[1])

"""Restore only complete, independent OSM intervals between original anchors.

Reject intervals that introduce a previously absent connection, a pavement
intersection, a structure conflict or a fresh mark on a surrounding path.
Outputs are optional, independent additions to the original alignments.
"""
import json,sys
import numpy as np
import shapely as sp
from route_crosscheck_paths import root,read,Mesh,sha
from route_crosscheck_path_fidelity import restored


def cook(label,site):
    name=f"place_{site:02}"
    base=root/"check"/label/name
    origin=np.array(read(base,"metadata")["origin_game_xyz"])
    local=lambda pts:(np.asarray(pts)-origin[[0,2]])*[1,-1]
    rawfile=root/f"logs/reference_nodes_{site:02}.json"
    raw=json.loads(rawfile.read_bytes())
    refs={w["id"]:w for w in raw["ways"]}
    source={w["id"]:w for w in read(base,"source")["ways"]}
    pinfile=root/"records/sole1"/f"{name}.alignment.json"
    previous=json.loads(pinfile.read_bytes())
    assert raw["sha256"]==previous["alignment_source"]["sha256"]
    assert sha(rawfile)==previous["evidence"]["reference_sha256"]
    net=read(base,"network")["corridors"]
    layout=read(base,"layout")["trimmed_corridors"]
    struct=read(base,"structures")
    mesh=Mesh(base)
    roads=sp.union_all(mesh.polys[mesh.road])
    buildings=sp.union_all([sp.Polygon(b["footprint_xy"]) for b in read(base,"buildings")["buildings"]])
    obstacles=sp.union_all([sp.Polygon(local(q["polygon_xz"])) for q in struct["lower_clearance_zones"] if q["level_id"]!=0])
    tracks={w["id"]:sp.LineString(local(w["points"])) for w in source.values() if len(w["points"])>1 and w["layer"]==0}
    result={}
    evidence={}
    for way,record in previous["evidence"]["roads"].items():
        if not record["review"]:continue
        w=source[way]
        ref=refs[way]
        assert ref["tags"]["highway"]==w["highway"] and ref["tags"].get("surface")==w["surface"]
        pts,anchors=restored(w,ref,origin)
        index=[i for i,c in enumerate(net) if way in c["source_way_ids"]]
        assert index and all(net[i]["level_id"]==0 for i in index)
        half=record["half_width_m"]
        all_xy=local(pts)
        keep=set(anchors)
        changes=[]
        for start,end in zip(anchors,anchors[1:]):
            if end<=start+1:continue
            old=sp.LineString(all_xy[[start,end]])
            new=sp.LineString(all_xy[start:end+1])
            wide=new.buffer(half,cap_style="flat")
            added=wide.difference(old.buffer(half,cap_style="flat"))
            nodes=ref["refs"][start+1:end]
            reject=[]
            if any(n in record["added_shared_nodes"] for n in nodes):reject.append("shared source node")
            if added.intersects(roads):reject.append("road")
            if wide.intersects(buildings) or wide.intersects(obstacles):reject.append("structure")
            if any(new.intersection(path).difference(old.intersection(path)).length>0 or
                   not new.intersection(path).difference(old.intersection(path)).is_empty
                   for k,path in tracks.items() if k!=way):reject.append("new axis contact")
            near=[]
            for i,t in enumerate(layout):
                if i in index or len(t["centerline"])<2:continue
                line=sp.LineString(local(t["centerline"]))
                if line.distance(new)>10:continue
                edge=sp.Polygon(local(t["carriageway_polygon"])) if len(t["carriageway_polygon"])>=3 else line
                if not edge.is_valid:edge=sp.make_valid(edge)
                if added.intersects(edge):reject.append("neighboring carriageway")
                near.append(float(wide.distance(edge)))
            delta=float(sp.hausdorff_distance(old,new))
            if delta<=half:reject.append("within half width")
            print(site,way,start,end,"delta",round(delta,3),"nearest paved approach",round(min(near,default=10.),3),reject)
            if reject:continue
            keep.update(range(start,end+1))
            changes.append(dict(start=start,end=end,delta_m=delta,nodes=nodes,
                nearest_road_m=float(wide.distance(roads)),nearest_building_m=float(wide.distance(buildings)),
                nearby_trimmed_clearance_m=min(near,default=None)))
        if not changes:continue
        chosen=sorted(keep)
        new_pts=[pts[i] for i in chosen]
        assert [pts[i]for i in anchors]==w["points"]
        assert new_pts[0]==w["points"][0] and new_pts[-1]==w["points"][-1]
        assert sp.LineString(new_pts).is_simple
        result[way]=new_pts
        evidence[way]=dict(source_nodes=ref["refs"],included_node_indices=chosen,original_anchors=anchors,
            original_tags=ref["tags"],retained_intervals=changes)
    out=dict(trail_alignments=result,ways={k:refs[k]["tags"] for k in result},
        alignment_source=previous["alignment_source"],evidence=dict(label=label,
        reference_sha256=sha(rawfile),original_sidecar_sha256=sha(pinfile),
        source_sha256=sha(base/"source.json"),network_sha256=sha(base/"network.json"),
        street_sha256=sha(base/"street.glb"),horizon_sha256=sha(base/"horizon.glb"),
        buildings_sha256=sha(base/"buildings.json"),roads=evidence))
    dest=root/"records/pathFidelityFollow"
    dest.mkdir(exist_ok=True)
    target=dest/f"{name}.alignment.json"
    target.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
    print("DONE",name,list(result),sha(target))


if __name__=="__main__":
    cook(sys.argv[1],1)
    cook(sys.argv[2],3)

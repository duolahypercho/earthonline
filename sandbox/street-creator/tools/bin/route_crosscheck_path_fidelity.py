"""Restore missing OSM shape points only between unchanged survey anchors."""
import collections,json,math,sys
import numpy as np
import shapely as sp
from route_crosscheck_paths import root,read,Mesh,sha


def restored(source,row,origin):
    xy=row["xy"]
    if None in xy or len(xy)<=len(source["points"]):return None
    points=[[round(origin[0]+x,3),round(origin[2]-y,3)]for x,y in xy]
    anchors=[]
    for existing in source["points"]:
        start=anchors[-1]+1 if anchors else 0
        k=next((i for i in range(start,len(points)) if math.dist(points[i],existing)<.072),None)
        if k is None:return None
        points[k]=existing
        anchors.append(k)
    if anchors[0]!=0 or anchors[-1]!=len(points)-1:return None
    if any(math.dist(a,b)<1.e-5 for a,b in zip(points,points[1:])):return None
    if not sp.LineString(points).is_simple:return None
    return points,anchors


def build(label,site):
    place=f"place_{site:02}"
    folder=root/"check"/label/place
    meta=read(folder,"metadata")
    origin=np.asarray(meta["origin_game_xyz"])
    rawfile=root/f"logs/reference_nodes_{site:02}.json"
    index=json.loads(rawfile.read_bytes())
    pin=next(x for x in json.loads((root/"records/sources.json").read_bytes())if x["source"]=="osm/SanFrancisco.osm.gz")
    assert pin["sha256"]==index["sha256"]
    refs={w["id"]:w for w in index["ways"]}
    ways={w["id"]:w for w in read(folder,"source")["ways"]}
    network=read(folder,"network")["corridors"]
    sections=read(folder,"sections")
    nodes=collections.defaultdict(set)
    for w in refs.values():
        for node in w["refs"]:nodes[node].add(w["id"])
    candidates={}
    pending={}
    for c,section in zip(network,sections):
        if c["highway"] not in {"path","footway"} or c["level_id"]!=0 or c["stairway"]:continue
        assert c["id"]==section["corridor_id"]
        half=.5*(section["carriage_left_m"]+section["carriage_right_m"])
        for k in c["source_way_ids"]:
            if k not in ways or k not in refs:continue
            w=ways[k]
            src=refs[k]
            if w["highway"]!=src["tags"].get("highway"):continue
            if src["tags"].get("surface")!=w.get("surface"):continue
            old=sp.LineString((np.asarray(w["points"])-origin[[0,2]])*[1,-1])
            if old.distance(sp.Point(0.,0.))>meta["halo_m"]:continue
            joined=restored(w,src,origin)
            if not joined:continue
            pts,anchors=joined
            raw=sp.LineString((np.asarray(pts)-origin[[0,2]])*[1,-1])
            distance=sp.hausdorff_distance(old,raw)
            if distance<=half:continue
            added=set(range(len(pts)))-set(anchors)
            new_shared=[src["refs"][i] for i in sorted(added) if len(nodes[src["refs"][i]])>1]
            candidates[k]=dict(points=pts,anchors=anchors,orig=old,revised=raw,half=half,
                new_shared=new_shared,raw=src,source=w,delta=distance)
    mesh=Mesh(folder)
    roads=sp.union_all(mesh.polys[mesh.road])
    all_tracks={k:sp.LineString((np.asarray(w["points"])-origin[[0,2]])*[1,-1])
                for k,w in ways.items()if len(w["points"])>1 and w["layer"]==0 and not w["bridge"] and not w["tunnel"]}
    align={}
    for way,row in candidates.items():
        old,new=row["orig"],row["revised"]
        half=row["half"]
        previous=old.buffer(half,cap_style="flat")
        adjusted=new.buffer(half,cap_style="flat")
        diff=adjusted.difference(previous)
        contact=diff.intersection(roads)
        extra=float(contact.area)
        terminal=None
        if extra>0:
            # An unchanged, already joined terminal can rotate its cut by a few
            # centimetres. Admit only a shrinking, contiguous end contact that
            # lies inside the adjusted end contact's own half-width band.
            before=old.intersection(roads)
            after=new.intersection(roads)
            for i in (0,-1):
                node=row["raw"]["refs"][i]
                anchor=sp.Point(old.coords[i])
                if len(nodes[node])<2 or not roads.covers(anchor):continue
                if before.geom_type!="LineString" or after.geom_type!="LineString":continue
                if not before.covers(anchor) or not after.covers(anchor):continue
                if after.length>before.length or adjusted.intersection(roads).area>previous.intersection(roads).area:continue
                # Round only for the geometric predicate at the shared cap.
                if not after.buffer(half,cap_style="flat").buffer(1e-8).covers(contact):continue
                terminal=dict(node=node,incident_ways=sorted(nodes[node]),
                    before_length_m=before.length,after_length_m=after.length,
                    before_area_m2=previous.intersection(roads).area,after_area_m2=adjusted.intersection(roads).area)
                break
        crossing=[key for key,other in all_tracks.items()
                  if key!=way and new.crosses(other) and not old.crosses(other)]
        risk=[]
        if row["new_shared"]:risk.append("new shared node")
        if crossing:risk.append("new crossing")
        if extra>0 and not terminal:risk.append("paved overlap")
        pending[way]=dict(tags=row["raw"]["tags"],source_nodes=row["raw"]["refs"],
            anchors=row["anchors"],max_axis_change_m=row["delta"],half_width_m=half,
            old_nodes=len(row["source"]["points"]),proposed_nodes=len(row["points"]),
            original_center_m=float(old.distance(sp.Point(0.,0.))),
            additional_road_overlap_m2=extra,terminal_contact=terminal,additional_crossings=crossing,
            added_shared_nodes=row["new_shared"],review=risk)
        if not risk:
            align[way]=row["points"]
            assert [align[way][i]for i in row["anchors"]]==row["source"]["points"]
        print(site,way,"raw",len(row["points"]),"axis delta",round(row["delta"],3),
              "extra road",round(extra,4),"new crossings",crossing,"shared",row["new_shared"],
              "KEEP" if way in align else "REVIEW")
    output=dict(trail_alignments=align,ways={k:refs[k]["tags"] for k in align},alignment_source=pin,evidence=dict(
        label=label,reference_sha256=sha(rawfile),source_sha256=sha(folder/"source.json"),
        origin_game_xyz=meta["origin_game_xyz"],roads= pending))
    dest=root/"records/pathFidelity"
    dest.mkdir(exist_ok=True)
    file=dest/f"{place}.alignment.json"
    file.write_text(json.dumps(output,allow_nan=False,indent=2)+"\n")
    print(place,"candidate",len(pending),"approved",len(align),sha(file))


if __name__=="__main__":
    for site in range(1,7):build(sys.argv[1],site)

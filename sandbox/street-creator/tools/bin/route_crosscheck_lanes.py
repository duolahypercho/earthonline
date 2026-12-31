"""Independently audit ordered through movements at absorbed divided junctions."""
import argparse
import numpy as np
import shapely as sp
from route_crosscheck import read, root
from swept_vehicle import Street, swept, unit


def direction(way):
    path=np.array(way["points"])
    if way["oneway"]=="Both" or len(path)<2:return None
    return path if way["oneway"]=="Forward" else path[::-1]


def directed_pairs(source, net):
    ways={w["id"]:w for w in source["ways"]}
    def count(w):
        roles=w["turn_lanes_forward"] if w["oneway"]=="Forward" else w["turn_lanes_backward"]
        return roles.count("ThroughOnly") if roles else w["lanes"] or 0
    for cluster in net["clusters"]:
        if len(cluster["legs"])<3 or cluster["level_id"]!=0:continue
        for leg in cluster["legs"]:
            for other in cluster["legs"]:
                a=net["corridors"][leg["corridor_idx"]]
                b=net["corridors"][other["corridor_idx"]]
                if a["id"]==b["id"] or a["name"]!=b["name"] or not a["name"]:continue
                if np.dot(leg["out_dir"],other["out_dir"])>-.70:continue
                for key in a["source_way_ids"]:
                    if key not in ways:continue
                    u=ways[key];prev=direction(u)
                    if prev is None or count(u)<2 or u["name"]!=a["name"]:continue
                    for dst in b["source_way_ids"]:
                        if dst not in ways or key==dst:continue
                        v=ways[dst];nxt=direction(v)
                        if nxt is None or count(u)!=count(v) or v["name"]!=b["name"]:continue
                        if np.linalg.norm(prev[-1]-nxt[0])>=.02:continue
                        da=unit(prev[-1]-prev[0]);db=unit(nxt[-1]-nxt[0])
                        if np.dot(da,db)<=.90:continue
                        yield cluster["id"],key+"→"+dst,a,b


def audit(label, site):
    path=root/f"check/{label}/place_{site:02d}"
    source=read(path,"source")
    net=read(path,"network")
    graph=read(path,"contract")["traffic_graph"]
    lanes={l["id"]:l for l in graph["lanes"]}
    local_origin=np.asarray(read(path,"metadata")["origin_game_xyz"])
    local=lambda points:(np.asarray(points)-local_origin)[:,[0,2]]*[1.,-1.]
    ways={w["id"]:w for w in source["ways"]}
    links=0
    chains=list(directed_pairs(source,net))
    for junction in net["clusters"]:
        if len(junction["legs"])<3:continue
        arms=[net["corridors"][leg["corridor_idx"]] for leg in junction["legs"]]
        for mid in sorted(set(junction["absorbed_way_ids"])):
            if mid not in ways or any(mid in a["source_way_ids"] for a in arms):continue
            via=ways[mid]
            middle=direction(via)
            if middle is None or not via["name"]:continue
            candidates=[]
            for c in arms:
                if c["name"]!=via["name"]:continue
                for key in c["source_way_ids"]:
                    if key not in ways:continue
                    w=ways[key]
                    v=direction(w)
                    if v is None or w["name"]!=via["name"]:continue
                    if np.linalg.norm(v[-1]-middle[0])<.02:candidates.append(("in",c))
                    if np.linalg.norm(v[0]-middle[-1])<.02:candidates.append(("out",c))
            incoming=[c for k,c in candidates if k=="in"]
            outgoing=[c for k,c in candidates if k=="out"]
            if len(incoming)!=1 or len(outgoing)!=1:continue
            first,last=incoming[0],outgoing[0]
            if "Both" not in (first["oneway"],last["oneway"]): continue
            chains.append((junction["id"],mid,first,last))
    for junction_id,mid,first,last in chains:
            arcs=[a for a in graph["turn_arcs"] if a["junction_id"]==junction_id and
                  a["movement"]=="Through" and a["legal"] and
                  lanes[a["from_lane_id"]]["kind"]=="Travel" and lanes[a["to_lane_id"]]["kind"]=="Travel" and
                  lanes[a["from_lane_id"]]["corridor_id"]==first["id"] and
                  lanes[a["to_lane_id"]]["corridor_id"]==last["id"]]
            if "→" in mid and len(arcs)<2:continue
            if not arcs or not all(lanes[a["from_lane_id"]]["role"]=="ThroughOnly" for a in arcs): continue
            assert arcs, ("missing through",mid)
            # Only the nominal patch has complete lane and vehicle surfaces.
            outside=min(sp.LineString(local(a["points_3d"])).distance(sp.Point(0.,0.)) for a in arcs)
            if outside>read(path,"metadata")["radius_m"]:continue
            src_ids=[a["from_lane_id"] for a in arcs]
            dst_ids=[a["to_lane_id"] for a in arcs]
            assert len(src_ids)==len(set(src_ids)) and len(dst_ids)==len(set(dst_ids)),("crossed assignment",mid)
            lines=[sp.LineString(local(a["points_3d"])) for a in arcs]
            widths=[min(lanes[s]["width_m"],lanes[t]["width_m"]) for s,t in zip(src_ids,dst_ids)]
            for i in range(len(lines)):
                for j in range(i+1,len(lines)):
                    clearance=lines[i].distance(lines[j])
                    target=min(3.048,widths[i],widths[j])
                    assert clearance>=target-.001,(mid,clearance,widths)
                    print(label,site,mid,"center-to-center",round(clearance,4),"required",round(target,4))
            if links==0:x=Street(label,site)
            for arc,line in zip(arcs,lines):
                assert x.allowed.covers(line),(mid,arc["id"],"off road")
                pts=sp.get_coordinates(sp.line_interpolate_point(line,np.linspace(0,line.length,501)))
                area=swept(pts,unit(np.gradient(pts,axis=0)))
                print(label,site,mid,arc["id"],"width",round(line.distance(x.allowed.boundary),3),
                      "body outside",round(area.difference(x.allowed).area,5),
                      "body to curb",round(area.distance(x.allowed.boundary),3))
            links+=1
    print(label,site,"directed continuations",links)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites",type=int,nargs="+")
    args=parser.parse_args()
    for i in args.sites:audit(args.label,i)

"""Recover only the node shared by two specified ways in the pinned city extract."""
import argparse, gzip, hashlib, json
from pathlib import Path
from xml.etree import ElementTree as ET


def shared_node(extract, digest, first, second):
    sha=hashlib.sha256(extract.read_bytes()).hexdigest()
    if sha!=digest:raise ValueError("Unverified local OSM extract")
    ways={}
    with gzip.open(extract,"rb") as f:
        stream=ET.iterparse(f,events=("start","end"))
        _,root=next(stream)
        for event,row in stream:
            if event!="end":continue
            if row.tag=="way":
                key=row.get("id")
                if key in (first,second):
                    ways[key]=dict(nodes=[t.get("ref") for t in row.findall("nd")],
                                   tags={t.get("k"):t.get("v")for t in row.findall("tag")})
                root.clear()
                if len(ways)==2:break
            elif row.tag=="node":
                root.clear()
    if len(ways)!=2:raise ValueError("Missing source way")
    nodes=set(ways[first]["nodes"])&set(ways[second]["nodes"])
    if len(nodes)!=1:raise ValueError("Non-unique shared junction")
    node=next(iter(nodes))
    if ways[first]["nodes"][-1]!=node:
        raise ValueError("Expected incoming source endpoint")
    with gzip.open(extract,"rb") as f:
        stream=ET.iterparse(f,events=("start","end"))
        _,root=next(stream)
        for event,row in stream:
            if event!="end" or row.tag!="node":continue
            if row.get("id")==node:
                return dict(sha256=sha,via_id=int(node),lat=float(row.get("lat")),lon=float(row.get("lon")),
                            from_way=first,to_way=second,from_tags=ways[first]["tags"],to_tags=ways[second]["tags"],
                            to_index=ways[second]["nodes"].index(node),
                            to_nodes=len(ways[second]["nodes"]),attribution="© OpenStreetMap contributors, ODbL-1.0")
            root.clear()
    raise ValueError("Shared node absent")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("extract",type=Path)
    ap.add_argument("sha256")
    ap.add_argument("from_way")
    ap.add_argument("to_way")
    args=ap.parse_args()
    print(json.dumps(shared_node(args.extract,args.sha256,args.from_way,args.to_way),indent=2))

"""Link a surveyed OSM parking aisle already stored in a SourceLot to its two service arms."""
from pathlib import Path
import json,sys,hashlib,shutil
import numpy as np
import shapely as sp
from swept_vehicle import root,read,Street


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare(label,record_name,out_name):
    folder=root/"check"/label/"place_04"
    file=root/"logs/reference_nodes_04.json"
    data=json.loads(file.read_text())
    raw={r["id"]:r for r in data["ways"]}
    src=read(folder,"source")
    ways={r["id"]:r for r in src["ways"]}
    origin=np.array(read(folder,"metadata")["origin_game_xyz"])[[0,2]]
    records=root/"records"/record_name
    hashes=read(folder,"record_hashes")
    assert all(digest(records/n)==h for n,h in hashes.items())
    inventory=json.loads((records/"place_04.json").read_text())
    candidates=[]
    for link in raw.values():
        if link["tags"].get("service")!="parking_aisle" or link["tags"].get("oneway")!="yes":continue
        if link["id"] in ways:continue
        head=[w for w in raw.values()if w["id"] in ways and w["refs"][-1]==link["refs"][0]]
        tail=[w for w in raw.values()if w["id"] in ways and w["refs"][0]==link["refs"][-1]]
        if len(head)!=1 or len(tail)!=1:continue
        a,b=head[0],tail[0]
        if not all(w["tags"].get("highway")=="service" and w["tags"].get("oneway")=="yes" for w in (a,b)):continue
        for w in (a,b):assert w["tags"]==inventory["ways"][w["id"]]
        q=np.array(link["xy"])*[1,-1]+origin
        matches=[(lot,line)for lot in src["lots"]for line in lot["aisles"]if len(line)==len(q) and np.max(np.linalg.norm(np.array(line)-q,axis=1))<.01]
        if len(matches)!=1:continue
        lot,line=matches[0]
        assert line[0]==ways[a["id"]]["points"][-1] and line[-1]==ways[b["id"]]["points"][0]
        assert sp.LineString(line).is_simple
        candidates.append(dict(way_id=link["id"],lot_id=lot["id"],from_way=a["id"],to_way=b["id"],tags=link["tags"],
                           from_tags=a["tags"],to_tags=b["tags"],node_ids=list(map(int,link["refs"])),
                           from_node=int(a["refs"][-1]),to_node=int(b["refs"][0]),points=line,
                           raw_xy=link["xy"],inferred_lanes=1,reason="Forward-only service aisle connecting two mapped service arms, lane count inferred from access direction."))
        print("mapped aisle",link["id"],"links",a["id"],b["id"],"length",sp.LineString(line).length,lot["id"])
    assert len(candidates)==1
    payload=dict(version=1,osm_sha256=data["sha256"],extract_sha256=digest(file),input_sha256=hashes["place_04.json"],aisles=candidates)
    out=root/"records"/out_name
    out.mkdir(exist_ok=False)
    for name in hashes:shutil.copyfile(records/name,out/name)
    (out/"place_04.aisles.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("DONE")


if __name__=="__main__":prepare(*sys.argv[1:])

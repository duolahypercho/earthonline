"""Retain detailed OSM nodes of a shared public road and connected cycle path."""
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
from swept_vehicle import root,read,length


def prepare(name):
    folder=root/"check/aligned/place_01"
    old=root/"records/mobility"
    record=read(old,"place_01")
    source=read(folder,"source")
    raw_file=root/"logs/reference_nodes_01.json"
    raw=json.loads(raw_file.read_text())
    assert record["alignment_source"]["sha256"]==raw["sha256"]
    ways={w["id"]:w for w in raw["ways"]}
    loaded={w["id"]:w for w in source["ways"]}
    origin=np.array(read(folder,"metadata")["origin_game_xyz"])[[0,2]]
    endpoints={}
    for id,w in loaded.items():
        if id not in ways:continue
        refs=ways[id]["refs"]
        for n,p in zip((refs[0],refs[-1]),(w["points"][0],w["points"][-1])):
            if n not in endpoints:endpoints[n]=p
            else:assert np.linalg.norm(np.array(endpoints[n])-p)<.001
    detail=[]
    for id in ("1516631661","8922372"):
        w=ways[id]
        assert record["ways"][id]==w["tags"]
        q=np.array(w["xy"])*[1,-1]+origin
        raw_points=q.copy()
        before=loaded[id]["points"]
        anchors=[]
        i=0
        for old_pt in before:
            idx=next(v for v in range(i,len(q)) if np.linalg.norm(q[v]-old_pt)<.072)
            q[idx]=old_pt
            anchors.append(idx)
            i=idx+1
        for j,n in enumerate(w["refs"]):
            if n in endpoints:
                assert np.linalg.norm(q[j]-endpoints[n])<.072
                q[j]=endpoints[n]
        assert np.array_equal(q[anchors],before)
        assert np.max(length(q-raw_points))<.072
        detail.append(dict(id=id,node_ids=list(map(int,w["refs"])),tags=w["tags"],raw_xz=raw_points.tolist(),
                           source_points=before,aligned_xz=q.tolist(),anchor_indices=anchors))
        print(id,len(before),len(q),len(anchors),"max source rounding",np.max(length(q-raw_points)))
    assert detail[0]["node_ids"][-1]==detail[1]["node_ids"][0]
    assert detail[0]["aligned_xz"][-1]==detail[1]["aligned_xz"][0]
    assert detail[0]["tags"]["lane_markings"]=="no"
    result=dict(version=1,osm_sha256=raw["sha256"],extract_sha256=hashlib.sha256(raw_file.read_bytes()).hexdigest(),
                source=record["alignment_source"],junction_node=detail[0]["node_ids"][-1],
                road=detail[0],cycleway=detail[1])
    target=root/"records"/name
    target.mkdir(exist_ok=False)
    for f in old.glob("place_01*.json"):shutil.copyfile(f,target/f.name)
    file=target/"place_01.shared_path.json"
    file.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("DONE",file,hashlib.sha256(file.read_bytes()).hexdigest())


if __name__=="__main__":prepare(sys.argv[1])

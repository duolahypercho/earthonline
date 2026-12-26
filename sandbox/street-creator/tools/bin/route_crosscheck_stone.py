"""Audit the pinned road layer, directional controls and active sign edits. Read-only."""
import gzip, hashlib, json, sys
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET


def read_file(path):
    return json.loads(path.read_text())


def day(s):
    return (s or "")[:10]


def city():
    folder=Path("eo-data/data")
    traffic=json.load(gzip.open(folder/"sf-way-traffic.json.gz"))
    print("direction snapshot",traffic["source"]["osm"])
    stops=read_file(folder/"sf-traffic-stops.json")["stops"]
    turns=read_file(folder/"sf-traffic-turns.json")["turns"]
    records=Path("../records/pairedFirst")
    refs={}
    for file in sorted(records.glob("place_??.json")):
        site=read_file(file)
        signs=site["survey_signs"]
        digests=Counter()
        for variant in sorted(records.parent.glob("*/"+file.name)):
            record=read_file(variant)
            observed=record.get("survey_signs") if isinstance(record,dict) else None
            if observed is not None:
                canonical=json.dumps(observed,sort_keys=True,separators=(",",":"),ensure_ascii=False)
                digests[hashlib.sha256(canonical.encode()).hexdigest()]+=1
        print("inventory variants",dict(digests))
        rows=[s for s in signs if s["sign_code"].startswith(("R1-","R3-","R5-","R6-"))]
        ways=site["ways"]
        refs.update(ways)
        nodes={str(n["id"]) for n in site["osm"]}
        related=[t for t in turns if t["from"] in ways or t["to"] in ways or str(t["via"]) in nodes]
        matched=[t for t in stops if str(t["id"]) in nodes]
        print(file.stem,"controls",len(rows),"edited",Counter(day(s.get("last_edited_date"))[:4] for s in rows),
              "capture",sorted(set(day(r.get("data_loaded_at")) for r in signs)),
              "stop nodes",len(matched),"turn restrictions",len(related))
        for s in rows:
            if s["sign_code"].startswith(("R3-1.","R3-2.","R3-4.","R3-18.")) or s.get("cnn")=="25042000":
                print(s["asset_id"],s["legend"],s.get("corner_side_facing"),s["status_code"],day(s.get("status_date")),day(s.get("replacement_date")),day(s.get("last_edited_date")))
        for s in signs:
            if s["asset_id"] in ("S103942","S279114","S204126","S211690","S211695","S284636"):
                print("street evidence",s["asset_id"],s["legend"],s.get("corner_side_facing"),s.get("loc_spec"),s["point"])
            if "TURN" in s["legend"] and any(term in s["legend"] for term in ("ON RED","EXC","AM","PM")):
                print("conditional",s["asset_id"],s["legend"])
        for t in related:print("turn",t)
    print("stone directions",*[r for r in traffic["ways"] if r["id"] in ("8921608","258613674")])
    print("stone stop",*[r for r in stops if r.get("way")=="8921608"])
    return refs,traffic["source"]["osm"]["sha256"]


def local_extract(path,digest,refs):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Unverified extract")
    nodes={}
    ways={}
    related=set()
    mismatch=[]
    focus={"8921608","258613674","65368710"}
    significant=lambda k:k in ("oneway","access","vehicle","motor_vehicle","highway","bus","psv","railway","service","restriction","turn:lanes","junction") or k.endswith(":conditional")
    with gzip.open(path,"rb") as f:
        stream=ET.iterparse(f,events=("start","end"))
        _,root=next(stream)
        for event,row in stream:
            if event!="end":continue
            kind=row.tag
            key=row.get("id")
            if kind=="node":
                if abs(float(row.get("lat"))-37.7948098)<.0017 and abs(float(row.get("lon"))+122.4091831)<.002:
                    nodes[key]=(row.attrib,{t.get("k"):t.get("v") for t in row.findall("tag")})
            elif kind=="way":
                ids=[e.get("ref") for e in row.findall("nd")]
                if key in refs or any(i in nodes for i in ids):
                    tags={t.get("k"):t.get("v") for t in row.findall("tag")}
                    if key in refs:
                        previous={k:v for k,v in refs[key].items() if significant(k)}
                        current={k:v for k,v in tags.items() if significant(k)}
                        if previous!=current:mismatch.append((key,previous,current))
                    if key in focus or tags.get("name") in ("Stone Street","Washington Street") or "65368710" in ids:
                        ways[key]=(ids,{k:row.get(k) for k in ("id","version","timestamp")},tags)
                        related.update(ids)
                    elif any(k in tags for k in ("railway","access","vehicle","motor_vehicle","psv","bus","access:conditional")):
                        if any(i in nodes and abs(float(nodes[i][0]["lat"])-37.7948098)<.0009 and abs(float(nodes[i][0]["lon"])+122.4091831)<.001 for i in ids):
                            print("nearby",key, {k:v for k,v in tags.items() if significant(k) or k=="name"})
            elif kind=="relation":
                members=[(m.get("type"),m.get("ref"),m.get("role")) for m in row.findall("member")]
                if any(i in focus or i in ways or i in related for _,i,_ in members):
                    tags={t.get("k"):t.get("v") for t in row.findall("tag")}
                    if tags.get("type") in ("restriction","route","access","enforcement") or any(significant(k) for k in tags):
                        print("relation",key,tags, [m for m in members if m[1] in focus or m[1] in ways or m[1] in related])
            if kind in ("node","way","relation"):root.clear()
    print("changed road tags",len(mismatch),mismatch[:8])
    for key,(ids,attrs,tags) in ways.items():
        print("axis",key,attrs,tags,ids)
        for i in ids:
            if i in nodes:
                node,t=nodes[i]
                if key in focus or any(significant(k) or k in ("barrier","traffic_sign") for k in t):
                    print("node",i,node.get("lat"),node.get("lon"),node.get("timestamp"),t)
    print("DONE")


if __name__=="__main__":
    refs,digest=city()
    local_extract(Path(sys.argv[1]),digest,refs)

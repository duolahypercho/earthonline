"""Find actual Muni bus traversals in the six sandbox windows.

Use route_type=3 GTFS trip shapes, not a stop proximity heuristic. Reduce
multiple trips with the same local alignment to a single path with all
observed route IDs. Preserve official geometry and record the archive hash.
"""
import csv, hashlib, io, json, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapely as sp
from swept_vehicle import root, read, unit, length


def window(site):
    label="raisedEast" if site==5 else "facing"
    folder=root/"check"/label/f"place_{site:02}"
    return folder,read(folder,"metadata"),read(folder,"source")["frame"]


def gtfs(archive):
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!="83902acaa5964eb07784ee5e6def5ac66a121a0fd05c1b126b62cd025f9d3f9e":
        raise ValueError("Check local GTFS archive provenance")
    with zipfile.ZipFile(archive) as z:
        def data(key):
            with z.open(key+".txt") as f:
                yield from csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig"))
        routes={r["route_id"]:r["route_short_name"] for r in data("routes") if r["route_type"]=="3"}
        trips=defaultdict(set)
        for t in data("trips"):
            if t["route_id"] in routes:
                trips[t["shape_id"]].add(routes[t["route_id"]])
        shapes=defaultdict(list)
        for p in data("shapes"):
            key=p["shape_id"]
            if key in trips:
                shapes[key].append((int(p["shape_pt_sequence"]),float(p["shape_pt_lon"]),float(p["shape_pt_lat"])))
    return digest,trips,shapes


def project(p,origin,frame):
    lon=(p[:,0]-frame["center_lon"])*frame["m_per_deg_lon"]*frame["scale"]-origin[0]
    lat=(p[:,1]-frame["center_lat"])*frame["m_per_deg_lat"]*frame["scale"]+origin[2]
    return np.column_stack([lon,lat])


def runs(p,limit):
    box=sp.box(-limit,-limit,limit,limit)
    possible=(np.minimum(p[:-1],p[1:])<=limit).all(axis=1)&(np.maximum(p[:-1],p[1:])>=-limit).all(axis=1)
    idx=np.array([j for j in np.flatnonzero(possible) if sp.intersects(box,sp.LineString(p[j:j+2]))])
    if not len(idx):return
    splits=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
    for r in splits:
        q=p[r[0]:r[-1]+2]
        if len(q)<2 or sp.LineString(q).distance(sp.Point(0,0))>120:continue
        yield q


def paths(archive):
    digest,trips,shapes=gtfs(archive)
    all_sites={}
    for site in range(1,7):
        folder,meta,frame=window(site)
        selected={}
        for shape,raw in shapes.items():
            p=project(np.array(sorted(raw))[:,1:],meta["origin_game_xyz"],frame)
            if np.any(np.min(p,axis=0)>175) or np.any(np.max(p,axis=0)<-175):continue
            for q in runs(p,175):
                key=tuple(np.round(q,3).ravel())
                item=selected.setdefault(key,dict(shapes=[],routes=[],path=q.tolist()))
                item["shapes"].append(shape)
                item["routes"]=sorted(set(item["routes"])|trips[shape])
        all_sites[site]=list(selected.values())
        print(site,len(selected),"local paths")
        for r in selected.values():
            p=np.asarray(r["path"])
            print(r["routes"],r["shapes"][:4],len(p),np.round(p[[0,-1]],1).tolist(),round(sp.LineString(p).distance(sp.Point(0,0)),1))
    result=root/"logs/route-crosscheck-muni.json"
    result.write_text(json.dumps(dict(sha256=digest,sites=all_sites),separators=(",",":"))+"\n")


if __name__=="__main__":
    paths(Path(sys.argv[1]))

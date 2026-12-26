"""Bind exterior posts only to measured municipal address stations and real sidewalk triangles."""
from pathlib import Path
import hashlib
import json
import math
import re
import sys
import numpy as np
import shapely as sp

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"bin"))
from spatial import load_glb_meshes
from cpu_verifier import CpuTriGrid

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(folder, stem):
    return json.loads((folder/(stem+".json")).read_bytes())

def surface(folder):
    meshes=load_glb_meshes(folder/"horizon.glb")
    grid=CpuTriGrid()
    for mesh in meshes.values():
        grid.add_mesh(mesh["pos"],mesh["tris"],mesh["tag"].removeprefix("halo_"))
    grid.finalize()
    return grid,meshes

def seat(grid,mesh,point):
    x,y=point
    hits=grid.hits_at(x,y)
    assert hits and hits[0][1]=="sidewalk",("no sidewalk at seat",point,hits)
    for angle in np.arange(8)*math.pi/4:
        hits=grid.hits_at(x+.53*math.cos(angle),y+.53*math.sin(angle))
        assert hits and hits[0][1]=="sidewalk",("invalid perimeter",point,hits)
    triangles=mesh["pos"][mesh["tris"]]
    ix=sp.STRtree(sp.polygons(triangles[:,:,:2])).query(sp.Point(point),predicate="intersects")
    assert len(ix)>0
    v=triangles[int(ix[0])]
    return v.tolist()

def register(folder,record,rows):
    metadata=load(folder,"metadata")
    origin=metadata["origin_game_xyz"]
    site=folder.name
    addr=root/"records/address_stations"/(site+".json")
    data=json.loads(record.read_bytes())
    posts={p["id"]:p for p in data["posts"]}
    active=[row for row in rows if math.hypot(*row["chosen"])>metadata["radius_m"]]
    if not active:return
    assert digest(addr) in addr.with_suffix(".NOTICE.txt").read_text()
    grid,meshes=surface(folder)
    mesh=next(m for m in meshes.values() if m["tag"]=="halo_sidewalk")
    supports=[]
    for row in active:
        post=posts[row["support"]]
        assert row["ref"].startswith("DataSF 3mea-di5p base station ")
        identifier=row["ref"].split()[-1]
        supports.append(dict(post_id=post["id"],plate_ids=row["plate_ids"],point=post["point"],
                             address_id=identifier,station_xy=row["target"],
                             triangle=seat(grid,mesh,row["chosen"])))
    path=record.with_suffix(".halo_supports.json")
    path.write_text(json.dumps(dict(schema_version=1,origin_game_xyz=origin,
                inventory_sha256=digest(record),station_sha256=digest(addr),
                supports=supports),indent=2)+"\n")

def validate(folder, record, main_grid, trial=None, *, metadata=None, exported=False):
    path=record.with_suffix(".halo_supports.json")
    if not path.exists():return {},None
    meta=metadata if metadata is not None else load(folder,"metadata")
    origin=meta["origin_game_xyz"]
    data=json.loads(record.read_bytes())
    posts={p["id"]:p for p in data["posts"]}
    survey={s["asset_id"]:s for s in data["survey_signs"]}
    proof=trial or json.loads(path.read_bytes())
    addr=root/"records/address_stations"/(folder.name+".json")
    assert proof["schema_version"]==1 and proof["origin_game_xyz"]==origin
    assert proof["inventory_sha256"]==digest(record)
    assert proof["station_sha256"]==digest(addr) and digest(addr) in addr.with_suffix(".NOTICE.txt").read_text()
    locations={r["id"]:r for r in json.loads(addr.read_bytes())}
    grid,meshes=surface(folder)
    mesh=next(m for m in meshes.values() if m["tag"]=="halo_sidewalk")
    authorized={}
    for row in proof["supports"]:
        post=posts[row["post_id"]]
        assert post["id"] not in authorized
        assert row["plate_ids"]==[p["id"] for p in post["plates"]]
        assert row["point"]==post["point"]
        source=locations[row["address_id"]]
        xy=[post["point"][0]-origin[0],origin[2]-post["point"][1]]
        assert meta["radius_m"]<math.hypot(*xy)<meta["context_radius_m"]-.53
        assert math.dist(xy,row["station_xy"])<18
        assert math.dist(xy,source["xy"])<36
        assert not main_grid.hits_at(*xy)
        assert all(not main_grid.hits_at(xy[0]+.53*math.cos(t),xy[1]+.53*math.sin(t))
                   for t in np.arange(8)*math.pi/4)
        actual=seat(grid,mesh,xy)
        assert actual==row["triangle"],"substituted or missing support triangle"
        for plate in post["plates"]:
            s=survey[plate["id"]]
            assert s["status_code"]=="IS" and s["point"]==plate["point"]
            assert s["sign_code"]==plate["code"] and s["streetname"]==source["street"]
            assert s["sign_support"]==plate["support"] and s["corner_side_facing"]==plate["corner"]
            match=re.search(r"\d+",s["loc_spec"])
            assert match and int(match[0])==source["number"]
        authorized[post["id"]]=row
    if proof.get("pedestrian_signals") or proof.get("junction_signs") or any(
            "ped_attachment" in post for post in posts.values()):
        from plates_review.junction_halo import check_signals
        extra = check_signals(folder, data, proof, origin, exported=exported)
        assert not authorized.keys() & extra.keys()
        for row in [*proof.get("pedestrian_signals", []), *proof.get("junction_signs", [])]:
            xy = [row["point"][0]-origin[0], origin[2]-row["point"][1]]
            if row.get("core"):
                assert row in proof["pedestrian_signals"] and math.hypot(*xy) < meta["radius_m"]
                main_mesh = next(m for m in load_glb_meshes(folder/"street.glb").values()
                                 if m["tag"]=="sidewalk")
                assert seat(main_grid,main_mesh,xy) == row["triangle"]
                continue
            assert meta["radius_m"] < math.hypot(*xy) < meta["context_radius_m"]-.53
            assert not main_grid.hits_at(*xy)
            assert all(not main_grid.hits_at(xy[0]+.53*math.cos(t),xy[1]+.53*math.sin(t))
                       for t in np.arange(8)*math.pi/4)
            assert seat(grid,mesh,xy) == row["triangle"]
        authorized.update(extra)
    return authorized,grid

def verified_signals(folder):
    """Only expect extra signals from the exact, independently checked record set."""
    hashes = load(folder, "record_hashes")
    filename = folder.name + ".json"
    witness_name = folder.name + ".halo_supports.json"
    if witness_name not in hashes:
        return set()
    matching = [p for p in (root / "records").glob("*/" + filename)
                if digest(p) == hashes[filename] and p.with_suffix(".halo_supports.json").is_file()
                and digest(p.with_suffix(".halo_supports.json")) == hashes[witness_name]]
    assert matching, "Missing source-bound exterior witness"
    record = matching[0]
    proof = json.loads(record.with_suffix(".halo_supports.json").read_bytes())
    if not proof.get("pedestrian_signals") and not proof.get("junction_signs"):
        return set()
    grid = CpuTriGrid()
    for mesh in load_glb_meshes(folder / "street.glb").values():
        grid.add_mesh(mesh["pos"],mesh["tris"],mesh["tag"])
    grid.finalize()
    validate(folder, record, grid, exported=True)
    return {row["signal_id"] for row in proof["pedestrian_signals"]}


if __name__=="__main__":
    label,record_set,site=sys.argv[1:4]
    site="place_"+site.zfill(2)
    folder=root/"check"/label/site
    record=root/"records"/record_set/(site+".json")
    grid=CpuTriGrid()
    for m in load_glb_meshes(folder/"street.glb").values():
        grid.add_mesh(m["pos"],m["tris"],m["tag"])
    grid.finalize()
    ids,context=validate(folder,record,grid)
    assert ids
    # Exercise wrong-ground, stale-identity and substitute-triangle failures.
    import copy
    reference=json.loads(record.with_suffix(".halo_supports.json").read_bytes())
    tested=0
    if reference["supports"]:
        for field,value in (("point",[0.,0.]),("plate_ids",["invalid"]),("address_id","bad"),
                   ("triangle",[[0.,0.,0.]]*3),("station_xy",[0.,0.])):
            trial=copy.deepcopy(reference)
            trial["supports"][0][field]=value
            try:
                validate(folder,record,grid,trial)
            except (AssertionError,KeyError):
                tested+=1
                continue
            raise ValueError(f"accepted {field} substitution")
    for group, controls in (
            ("pedestrian_signals", [("signal_id", "signal_0"), ("head_id", 0),
                                    ("crosswalk_id", 0), ("point", [0., 0.]), ("triangle", [])]),
            ("junction_signs", [("way_id", "0"), ("approach_lane_ids", []),
                                ("junction_id", 0), ("station_xy", [0., 0.]), ("triangle", [])])):
        if not reference.get(group):
            continue
        for field, value in controls:
            trial = copy.deepcopy(reference)
            trial[group][0][field] = value
            try:
                validate(folder,record,grid,trial)
            except (AssertionError, KeyError, StopIteration):
                tested += 1
                continue
            raise ValueError(f"accepted {group} {field} substitution")
    print("HALO_SUPPORTED",site,len(ids),"with",tested,"negative controls",flush=True)

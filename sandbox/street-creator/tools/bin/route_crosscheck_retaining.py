"""Offline OSM retaining-wall observations, in the street exports' ENU frame.
Keep full source geometry and tags. A wall height is not inferred from a line.
"""
import gzip,json,math,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import shapely as sp
from swept_vehicle import root,read,load_glb_meshes
from route_crosscheck_replay import sha


def decode():
    manifest=json.loads((root/"records/sources.json").read_bytes())
    pin=next(x for x in manifest if x["source"]=="osm/SanFrancisco.osm.gz")
    external=Path(json.loads((root/"repo.local.json").read_text())["asset_root"])/"external"
    path=external/pin["source"]
    assert sha(path)==pin["sha256"]
    nodes={}
    walls=[]
    with gzip.open(path) as data:
        for _,item in ET.iterparse(data,events=["end"]):
            if item.tag=="node":
                nodes[item.get("id")]=(float(item.get("lon")),float(item.get("lat")))
            elif item.tag=="way":
                tags={t.get("k"):t.get("v")for t in item.findall("tag")}
                if (tags.get("barrier")=="retaining_wall" or tags.get("wall")=="retaining_wall"
                      or tags.get("man_made")=="retaining_wall" or tags.get("retaining_wall")=="yes"):
                    ids=[q.get("ref")for q in item.findall("nd")]
                    walls.append((item.get("id"),ids,tags))
            else:continue
            item.clear()
    return pin,[(wid,ids,tags,[nodes[q]for q in ids]) for wid,ids,tags in walls if all(q in nodes for q in ids)]


def map_lines(folder,source):
    meta=read(folder,"metadata")
    frame=read(folder,"source")["frame"]
    x,_,z=meta["origin_game_xyz"]
    walls=[]
    for way,ids,tags,geo in source:
        east=[(lon-frame["center_lon"])*frame["m_per_deg_lon"]*frame["scale"]-x for lon,lat in geo]
        north=[(lat-frame["center_lat"])*frame["m_per_deg_lat"]*frame["scale"]+z for lon,lat in geo]
        poly=np.stack([east,north],axis=1)
        if len(poly)<2:continue
        line=sp.LineString(poly)
        dist=line.distance(sp.Point(0.,0.))
        if dist>meta["halo_m"]:continue
        walls.append(dict(way_id=way,node_ids=ids,tags=tags,source_lon_lat=geo,enu_xy_m=poly.tolist(),
                          nearest_m=dist,in_core=dist<=meta["radius_m"],length_m=line.length))
    return sorted(walls,key=lambda q:int(q["way_id"]))


def surfaces(folder):
    groups={}
    for stem in ("street","horizon"):
        for m in load_glb_meshes(folder/(stem+".glb")).values():
            tag=m["tag"].removeprefix("halo_")
            if tag not in {"asphalt","gutter","junction_pad","sidewalk","curb_top","curb_top_red","median",
                           "retaining_wall","curb_ramp","verge","bike_lane"}:continue
            tri=m["pos"][m["tris"]].astype(float)
            if tag=="retaining_wall":
                polys=sp.linestrings(tri[:,:,:2])
                keep=sp.length(polys)>0.
            else:
                polys=sp.polygons(tri[:,:,:2])
                keep=sp.area(polys)>0.
            groups.setdefault(tag,[]).extend(polys[keep])
    return {tag:sp.union_all(parts)for tag,parts in groups.items()}


def compare(data,mesh):
    line=sp.LineString(data["enu_xy_m"])
    crossing={tag:float(line.intersection(poly).length)for tag,poly in mesh.items()
              if tag!="retaining_wall" and line.intersects(poly)}
    wall=mesh.get("retaining_wall")
    return dict(way_id=data["way_id"],length_m=line.length,surface_crossings_m=crossing,
        nearest_mesh_wall_m=float(line.distance(wall)) if wall is not None else None,
        length_within_10cm_of_mesh_wall_m=float(line.intersection(wall.buffer(.10)).length) if wall is not None else 0.)


def main(label="wing7"):
    pin,lines=decode()
    out=root/"records/retainingWalls"
    out.mkdir(exist_ok=True)
    for i in range(1,7):
        place=f"place_{i:02}"
        folder=root/"check"/label/place
        meta=read(folder,"metadata")
        frame=read(folder,"source")["frame"]
        walls=map_lines(folder,lines)
        record=dict(source=pin,origin_game_xyz=meta["origin_game_xyz"],frame=frame,
            coordinate_system="Local east and north m from the site origin",walls=walls)
        path=out/f"{place}.retaining.json"
        path.write_text(json.dumps(record,allow_nan=False,indent=2)+"\n")
        proof=dict(site=i,label=label,record_sha256=sha(path),street_sha256=sha(folder/"street.glb"),
                   horizon_sha256=sha(folder/"horizon.glb"),checks=[])
        if walls:
            mesh=surfaces(folder)
            proof["checks"]=[compare(w,mesh)for w in walls]
        log=root/f"logs/route-crosscheck-retaining-{label}-{i:02}.json"
        log.write_text(json.dumps(proof,allow_nan=False,indent=2)+"\n")
        print(place,"walls",len(walls),"core",sum(w["in_core"]for w in walls),
              [(v["way_id"],round(v["length_m"],2),round(v["nearest_mesh_wall_m"] or -1.,2))for v in proof["checks"]],flush=True)
    print("DONE")


if __name__=="__main__":main(*sys.argv[1:])

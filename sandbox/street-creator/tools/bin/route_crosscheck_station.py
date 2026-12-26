"""Independent 3D recheck of the visible bus at the selected accepted station."""
import os
from pathlib import Path
import hashlib, json, struct, sys
import numpy as np
import shapely as sp
from spatial import load_glb_meshes
from route_crosscheck_bus import Street, root, vehicle, footprints, sweep, unit, length


def glb_parts():
    source=Path(os.environ["EO_REPO_ROOT"]) / "public/assets/vehicles/city-bus/cityBus-lod0.glb"
    payload=source.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==vehicle()[0]["sha256"]
    size=struct.unpack_from("<I",payload,12)[0]
    doc=json.loads(payload[20:20+size])
    def arr(idx):
        a=doc["accessors"][idx]
        b=doc["bufferViews"][a["bufferView"]]
        dtype={5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        columns={"VEC3":3,"SCALAR":1}[a["type"]]
        stride=np.dtype(dtype).itemsize
        return np.ndarray((a["count"],columns),dtype=dtype,buffer=payload,
                          offset=28+size+a.get("byteOffset",0)+b.get("byteOffset",0),
                          strides=(b.get("byteStride",stride*columns),stride))
    def visit(idx,parent):
        n=doc["nodes"][idx]
        transform=np.eye(4)
        if "matrix" in n:transform=np.array(n["matrix"]).reshape(4,4).T
        else:transform[:3,3]=n.get("translation",[0,0,0])
        transform=parent@transform
        if "mesh" in n:
            for prim in doc["meshes"][n["mesh"]]["primitives"]:
                points=arr(prim["attributes"]["POSITION"])@transform[:3,:3].T+transform[:3,3]
                yield n["name"],points[arr(prim["indices"]).reshape(-1,3)]
        for child in n.get("children",[]):yield from visit(child,transform)
    axes=np.mean([n["translation"] for n in doc["nodes"] if n.get("name") in ("Wheel_RL","Wheel_RR")],axis=0)
    return axes,[p for k in doc["scenes"][0]["nodes"] for p in visit(k,np.eye(4))]


def station(label):
    x=Street(label,3)
    d=json.loads((root/"logs/plates_review/full_bus_forestFlags.json").read_text())
    sidecar=json.loads((root/"render/busFinalWide/place_03/bus_96.json").read_text())
    q,h=np.array(d["rear_axles"]),np.array(d["headings"])
    required=[96,218]
    assert np.array_equal(q[96],sidecar["rear_axle_xyz"][:2])
    assert np.array_equal(h[96],sidecar["heading_xy"])
    report,body,outline,wheels=vehicle()
    rows=[]
    for idx in required:
        row=dict(index=idx,xy=q[idx].tolist(),heading=h[idx].tolist())
        for key,shape in (("body",body),("outline",outline)):
            footprint=sp.Polygon(footprints(q[idx],h[idx],shape))
            lost=footprint.difference(x.allowed)
            row[key]=dict(outside_m2=float(lost.area),margin_m=float(footprint.distance(x.allowed.boundary)))
        row["tyres_on_road"]=bool(np.all(sp.contains_xy(x.allowed,*footprints(q[idx],h[idx],wheels).T)))
        print(label,row)
        rows.append(row)
    rear,parts=glb_parts()
    anchor=np.array(sidecar["rear_axle_xyz"])
    grade=np.asarray(sidecar["grade_xy"])
    up=unit(np.r_[-grade,1.])
    forward=unit(np.r_[h[96],h[96]@grade])
    mat=np.column_stack([np.cross(up,forward),up,forward])
    assert np.allclose(mat.T@mat,np.eye(3),atol=1e-6)
    curb=[]
    for g in load_glb_meshes(x.folder/"street.glb").values():
        if g["tag"] not in ("curb_top","curb_top_red","curb_face","curb_face_red","sidewalk"):continue
        tri=g["pos"][g["tris"]].astype(float)
        curb.extend(tri[length(tri[:,:,:2].mean(axis=1)-q[96])<15])
    curb=np.asarray(curb)
    projected=sp.polygons(curb[:,:,:2])
    hull=sp.Polygon(footprints(q[96],h[96],outline))
    mask=sp.intersects(projected,hull)
    relevant=curb[mask]
    region=sp.union_all(projected[mask])
    top=float(np.max(relevant[:,:,2]))
    candidates=[]
    for name,tri in parts:
        if name.startswith("Tyre_"):continue
        world=(tri-rear)@mat.T+anchor
        projected=sp.polygons(world[:,:,:2])
        overlap=sp.intersects(projected,region)
        if not np.any(overlap):continue
        candidates.append((name,float(world[overlap,:,2].min())))
    assert candidates
    min_height=min(z for n,z in candidates)
    physical=dict(street_top_max=top,body_min=min_height,conservative_height_gap_m=min_height-top,
                  parts=sorted(candidates,key=lambda x:x[1]))
    print(label,"overlapping 3D parts",len(candidates),"minimum height",round(min_height,4),"maximum ground",round(top,4),
          "lower bound",round(min_height-top,4))
    output=dict(label=label,selected=rows,station96=physical,full_body=sweep(x,q,h,body),
                full_outline=sweep(x,q,h,outline),tyre_off_m=[sp.LineString(v).difference(x.allowed).length
                        for v in footprints(q,h,wheels).transpose(1,0,2)])
    (root/f"logs/route-crosscheck-station-{label}-03.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    for label in sys.argv[1:]:station(label)
    print("DONE")

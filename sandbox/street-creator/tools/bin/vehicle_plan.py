"""Compact plan view of the exact, moving Fulton clearance test."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import shapely as sp

from swept_vehicle import Street, footprints, unit, root, load_glb_meshes
from paired_passage import car, sweep
from vehicle_motion import OUTPUT, PROOF, WALKS
from vehicle_inputs import pair_source, provenance, export, LOGS, camera_digest


def path(g):
    if g.is_empty:
        return ""
    if isinstance(g, sp.Polygon):
        return "".join("M" + " ".join("%.3f,%.3f" % p for p in r.coords[:-1]) + "Z"
                       for r in [g.exterior, *g.interiors])
    return "".join(path(p) for p in getattr(g, "geoms", []))


def create(label):
    d = json.loads(OUTPUT.read_bytes())
    mo = d["motion"]
    if "proof" in d:
        src, proof = pair_source(label, LOGS / d["proof"]["source_file"])
        assert d["proof"] == provenance(export(label, 1), src)
        assert mo["street_sha256"] == d["proof"]["street_sha256"]
        assert mo["camera_sha256"] == camera_digest(mo["frames"])
    else:
        src, proof = PROOF, json.loads(PROOF.read_bytes())
    assert mo["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    dim = proof["vehicle"]
    assert dim["sha256"] == d["sha256"]
    street = Street(label, 1)
    assert np.allclose(street.origin, d["origin"], atol=1.e-6)
    cars = np.transpose(np.array([r[6] for r in mo["frames"]]), (1,0,2))
    xy, heading = cars[:,:,:2], cars[:,:,3:5]
    shape = car(dim, proof["margin_m"])
    env = [sweep(points, angles, shape) for points,angles in zip(xy,heading)]
    inst = [sp.polygons(footprints(p,h,shape)) for p,h in zip(xy,heading)]
    assert all(street.allowed.covers(g) for g in env)
    gap = float(env[0].distance(env[1]))
    lane = min(g.distance(street.allowed.boundary) for g in env)
    assert abs(mo["between_cars_m"]-gap) < 1.e-5
    assert abs(mo["clearance_m"]-lane) < 1.e-5
    near = sp.distance(inst[0],inst[1])
    edge = sp.distance(inst, street.allowed.boundary).min(axis=0)
    closest = int(near.argmin())
    border = int(edge.argmin())
    print("Sweep",gap,lane,"instantaneous",near.min(),closest,edge.min(),border)
    # Rotate the map only. There is no fitted scale or camera perspective.
    u = unit(xy[:,-1,:].mean(axis=0) - xy[:,0,:].mean(axis=0))
    basis = np.stack((u, [u[1],-u[0]])).T
    origin = xy[:,0,:].mean(axis=0)
    point = lambda q: np.round((q-origin) @ basis,9)
    def project(g):
        return sp.transform(g,point)
    left,top,right,bottom = sp.union_all([project(g) for g in env]).bounds
    width = right-left+4.
    height = max((bottom-top)+3.,width*0.34)
    x = left-2.
    y = (top+bottom-height)/2.
    region = sp.box(x,y,x+width,y+height)
    close = lambda g: path(project(g).intersection(region).simplify(.01))
    marks = []
    for mesh in load_glb_meshes(street.folder/"street.glb").values():
        if mesh["tag"] != "marking_crosswalk":
            continue
        polys = sp.polygons(mesh["pos"][mesh["tris"],:2])
        marks.extend(polys)
    frames = []
    for k in range(len(near)):
        poses = []
        for pos,fwd in zip(xy[:,k,:],heading[:,k,:]):
            a,b = fwd @ basis
            poses.append([*np.round(point(pos),4),round(float(np.degrees(np.arctan2(b,a))),3)])
        frames.append([poses, round(float(near[k]),4),round(float(edge[k]),4)])
    kerb = point(np.array(proof["kerb_points"]))
    mouth = int(np.linalg.norm(xy.mean(axis=0) + heading.mean(axis=0) * dim['rear_axle_local'][1]
                               - np.array(proof["kerb_points"]).mean(axis=0),axis=1).argmin())
    plan = dict(box="%.3f %.3f %.3f %.3f" % (x,y,width,height), fps=mo["fps"],frames=frames,
                asphalt=close(street.road), bars=close(sp.union_all(marks)),
                kerb=np.round(kerb,4).tolist(),sweep=[close(g) for g in env],
                length=dim["length_m"], span=dim["width_m"], axle=dim["rear_axle_local"][1],
                width=dim["body_width_m"], wheelbase=dim["wheelbase_m"],
                over=proof["margin_m"], closest=closest, edge=border, opening=mouth,
                curb_m=proof["min_kerb_span_m"],gap_m=gap,edge_m=lane,nearest_m=float(near.min()))
    target = WALKS / "passage.js"
    target.write_text("window.passage="+json.dumps(plan,separators=(",",":"),allow_nan=False)+";\n")
    print(target.name,target.stat().st_size,plan["box"],"opening",mouth,"middle",plan["kerb"])


if __name__=="__main__":
    create(sys.argv[1])

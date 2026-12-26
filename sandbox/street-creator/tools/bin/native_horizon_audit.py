"""Read-only audit of staged and newly packed native context."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import shapely as sp
from fronts import root, load_glb_meshes, polygons


def check(scene, destination):
    scene=scene.resolve()
    audit=json.loads((scene/"scene_audit.json").read_bytes())
    folder=Path(audit["export_dir"])
    meta=json.loads((folder/"metadata.json").read_bytes())
    raw=gzip.decompress((destination/scene.name/"horizon.eo.json.gz").read_bytes())
    data=json.loads(raw)
    assert data["version"]==1 and data["origin"]==meta["origin_game_xyz"]
    handoff=audit["horizon"].get("ground_handoff",{})
    assert data.get("seam","underlap")==("measured" if handoff else "underlap")
    faces=np.asarray(data["faces"])
    xyz=np.cumsum(data["delta"],axis=0,dtype=np.int64)
    assert len(xyz)==len(data["cover"])
    assert len(faces)==audit["horizon"]["far_surface_triangles"]
    assert len(data["trees"])==audit["horizon"]["distant_canopy_clusters"]
    if "hillside" in data:
        anchors=np.asarray(data["hillside"],dtype=float).reshape((-1,4))*.001
        assert len(anchors)==audit["props_and_dressing"].get("skirt_hillside_trees",0)
        if len(anchors):
            assert np.isfinite(anchors).all() and np.all((anchors[:,3]>=1.)&(anchors[:,3]<=100.))
            points=sp.points(anchors[:,:2])
            path=json.loads((folder/"camera_path.json").read_bytes())["frames"]
            walk=sp.LineString([v["foot_xyz"][:2]for v in path])
            lots=[sp.Polygon(b["footprint_xy"])for b in json.loads((folder/"buildings.json").read_bytes())["buildings"]]
            nearest=sp.distance(points,walk).min()
            assert nearest>=1.85 and (not lots or not np.any(sp.intersects(points,sp.union_all(lots))))
            print(scene.name,"hillside",len(points),"nearest walk m",round(nearest,3),flush=True)
    assert faces[:,:3].max()<len(xyz)
    source=np.array(data["origin"])
    projected=(xyz*.001+source[[0,2,1]]*[1,-1,1]).astype("f").astype("d")
    local=projected-source[[0,2,1]]*[1,-1,1]
    tri=local[faces[:,:3]]
    area=sp.area(polygons(tri))
    change=np.max(abs(xyz*.001-local))
    assert change<.001
    assert np.isfinite(tri).all()
    radii=np.linalg.norm(tri[:,:,:2],axis=2)
    near=tri[radii.min(axis=1)<270]
    source_tri=[]
    for f in ("street.glb","terrain_skirt.glb","horizon.glb"):
        for m in load_glb_meshes(folder/f).values():
            if any(k in m["tag"] for k in ("marking","curb_face","retaining_wall","rail")):
                continue
            v=m["pos"][m["tris"]]
            r=np.linalg.norm(v[:,:,:2],axis=2)
            source_tri.append(v[(r.max(axis=1)>195.) & (r.min(axis=1)<280.)])
    raw_faces=polygons(np.concatenate(source_tri))
    source_shape=sp.union_all(raw_faces[sp.area(raw_faces)>1.e-9])
    added=polygons(near)
    overlap=sp.area(sp.intersection(added[sp.area(added)>1.e-9],source_shape)).sum()
    cover=np.asarray(data["cover"])
    ocean=abs(projected[:,2])<.001
    marine=int(np.count_nonzero(ocean & (cover==80)))
    if handoff:
        assert marine>=handoff["marine_samples"]
        if meta["data_mode"]=="world_only":
            assert np.all(ocean[cover==80])
    print(scene.name,"seam",data.get("seam","underlap"),"sea samples",marine,
          "cover",dict(Counter(cover.tolist())),"faces",len(faces),
          "vertices",len(xyz),"transport max mm",round(change*1000,5),
          "overlap m2",round(float(overlap),7),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("scenes",type=Path,nargs="+")
    args=ap.parse_args()
    for scene in args.scenes:
        check(scene,args.output)
    print("PASS")

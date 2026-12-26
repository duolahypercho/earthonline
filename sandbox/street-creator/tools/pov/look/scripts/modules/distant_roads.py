"""Carry the native materials onto the surveyed right of way in the distance."""
import io
import json
from pathlib import Path
import subprocess
import bpy
import numpy as np

def project(export, obj, terrain, lots, trees, sidewalk_angle, cover, origin):
    root=Path(__file__).resolve().parents[4]
    if not (root/"records/curbs"/(export.name+".blocks-0.geojson")).is_file():
        return trees, {}
    current=terrain.vertices.reshape(-1,3)
    pts=np.asarray([(x,y) for x,y,h in trees],float).reshape(-1,2)
    src=io.BytesIO()
    np.savez(src,base=current[terrain.faces],trees=pts,
            lots=np.frombuffer(json.dumps(lots,allow_nan=False).encode(),np.uint8))
    cmd=[str(root/"qa-py/bin/python"),"-B",str(root/"bin/extend_roads.py"),str(export)]
    blob=subprocess.check_output(cmd,input=src.getvalue())
    with np.load(io.BytesIO(blob),allow_pickle=False) as item:
        faces=item['xyz']
        codes=item['typ']
        info=json.loads(item['stats'].tobytes())
    v,idx=np.unique(faces.reshape(-1,3),axis=0,return_inverse=True)
    idx=idx.reshape(-1,3)
    if not np.isfinite(v).all() or len(codes)!=len(idx):
        raise ValueError("Invalid distant terrain")
    old=obj.data
    mesh=bpy.data.meshes.new("Surveyed terrain")
    mesh.from_pydata(v.tolist(), [], idx.tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set('uv',np.ascontiguousarray(faces[:,:,:2]).ravel())
    if terrain.cover is not None:
        xs=v[:,0]+origin[0]
        zs=origin[2]-v[:,1]
        codes_at_vertex=cover.classes(xs,zs)
        layer=mesh.color_attributes.new(name="eo_far_cover",type="FLOAT_COLOR",domain="POINT")
        colors=np.ones((len(v),4),dtype=np.float32)
        for code,rgb in ((10,(.57,.82,.56)), (30,(1.15,1.08,.82)), (50,(.91,.93,.97)), (80,(.45,.77,1.30))):
            colors[codes_at_vertex==code,:3]=rgb
        layer.data.foreach_set("color", colors.ravel())
    mesh.materials.append(old.materials[0])
    # Respect the distance tier without changing the nearby materials.
    import pbr_materials as pbr
    from lighting_camera import apply_coastal_aerial_haze
    for surface in (pbr.build_asphalt_material("far_road", allow_4k=False),
                    pbr.sidewalk_finish("far_paving", False, sidewalk_angle)):
        nt=surface.node_tree
        out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
        source=out.inputs["Surface"].links[0].from_socket
        apply_coastal_aerial_haze(nt,source,out,dist_start=185.,dist_end=620.,haze_min=.03,haze_max=.45,haze_strength=1.55)
        mesh.materials.append(surface)
    mesh.polygons.foreach_set("material_index",np.asarray(codes,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth",np.ones(len(idx),dtype=np.bool_))
    mesh.update()
    obj.data=mesh
    if old.users==0:
        bpy.data.meshes.remove(old)
    mesh.name="Distant_SF_Terrain"
    exclude=set(info["excluded_roots"])
    return [row for i,row in enumerate(trees) if i not in exclude],info

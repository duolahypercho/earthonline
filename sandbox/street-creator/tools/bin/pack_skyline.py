"""Offline cook of the saved patch surroundings for Earth Online.

One versioned compressed sidecar. All positions in local millimetres. The
ground comes from the original DEM with measured road and pavement cuts.
No texture payload, near geometry or new collision surfaces.
"""
import argparse
import bpy
import gzip
import json
import sys
import math
import numpy as np
from pathlib import Path
from mathutils import Vector

def read_array(items, attr, shape, dtype=np.float32):
    data=np.empty(shape,dtype)
    items.foreach_get(attr,data.ravel())
    return data

def positions(mesh):
    result=read_array(mesh.vertices,'co',(len(mesh.vertices),3))
    if not np.isfinite(result).all():
        raise ValueError("invalid horizon coordinates")
    return result

def silhouettes():
    # Each outer wall is a vertical quad extending into the terrain by
    # eight metres below the original foot, with constant head and sill.
    obj=bpy.data.objects['Distant_SF_Buildings']
    assert obj.matrix_world.is_identity
    d=obj.data
    pos=positions(d)
    size=read_array(d.polygons,"loop_total",len(d.polygons),np.int32)
    offset=size.cumsum()-size
    vi=read_array(d.loops,"vertex_index",len(d.loops),np.int32)
    ix=offset[size==4,None]+np.arange(4)[None,:]
    quad=pos[vi[ix]]
    # The nearer silhouettes have separate wall vertices and deep footings.
    # Distant simple extrusions share their corners with the roof polygon.
    uses=np.bincount(vi,minlength=len(pos))
    joined=(uses[vi[ix[:,0]]]>1) & (uses[vi[ix[:,1]]]>1)
    mask=((np.ptp(quad[:,:,2],axis=1)>14.) | (joined & (quad[:,2,2]-quad[:,0,2]>2.9))) & (np.abs(quad[:,0,2]-quad[:,1,2])<.01)
    joined=joined[mask]
    ix=ix[mask]
    quads=quad[mask]
    color=d.color_attributes["bldg_col"]
    rgb=read_array(color.data,"color",(len(color.data),4))[:,:3]
    col=np.rint(np.clip(rgb[ix[:,0]],0.,1.)**(1./2.2)*255.).astype(int)
    loop=[]
    out=[]
    for wall,tint,simple in zip(quads,col,joined):
        a,b,c,e=wall
        if not np.array_equal(a[:2],e[:2]) or not np.array_equal(b[:2],c[:2]):
            continue
        if loop and not np.array_equal(loop[-1][:2],a[:2]):
            # Earlier saves elided a sub-mm wall when collapsing a clipped
            # hairline return. Keep both ends in the native footprint.
            if np.linalg.norm(loop[-1]-a) > .001:
                raise ValueError(("unclosed wall loop", len(out),loop[-1],a))
            loop.append(a)
        if not loop: loop=[a]
        loop.append(b)
        if len(loop)<4 or not np.array_equal(loop[0][:2],b[:2]): continue
        # Preserve these precise footprint coordinates. A tiny relief around
        # a fitted street corner must survive conversion to native metres.
        ring=np.array(loop[:-1],float)[:,:2]
        low,high=float(a[2]),float(c[2])
        if high<=low:raise ValueError('inverted wall')
        out.append([ring.tolist(),low,high,tint.tolist(),bool(simple)])
        loop=[]
    if loop:raise ValueError('incomplete building ring')
    return out

def canopy(hillside=False):
    records=[]
    prefix="fw_hillside_tree_" if hillside else "dist_sf_tree_"
    instances=bpy.context.scene.objects if hillside else bpy.data.collections["02_Terrain_Skirt"].objects
    for o in instances:
        if o.hide_render or not o.name.startswith(prefix) or not o.instance_collection:
            continue
        mat=o.matrix_world
        bounds=[mat @ p.matrix_world @ Vector(v) for p in o.instance_collection.all_objects
                if p.type=="MESH" for v in p.bound_box]
        if not bounds:continue
        height=max(b.z for b in bounds)-o.location.z
        if not (1.<height<100.): raise ValueError((o.name,height))
        records.append([round(float(x)*1000) for x in (*o.location,height)])
    return records

def ground(origin, measured):
    obj=bpy.data.objects["Distant_SF_Terrain"]
    assert obj.matrix_world.is_identity
    d=obj.data
    xyz=positions(d)
    n=len(d.polygons)
    if len(d.loops)!=n*3: raise ValueError("nontriangle in DEM")
    faces=read_array(d.loops,'vertex_index',(n,3),np.int32)
    materials=read_array(d.polygons,'material_index',n,np.int32)
    cover=np.zeros(len(xyz),np.uint8)
    if "eo_far_cover" in d.color_attributes:
        attr=d.color_attributes["eo_far_cover"]
        assert attr.domain=="POINT"
        values=read_array(attr.data,"color",(len(xyz),4))
        for code,tint in ((10,(.57,.82,.56)),(30,(1.15,1.08,.82)),(50,(.91,.93,.97)),(80,(.45,.77,1.30))):
            cover[np.linalg.norm(values[:,:3]-tint,axis=1)<.01]=code
    if measured:
        # The world-only land grid and the city seabed grid are registered
        # independently. An inland pond or a low land cell is not ocean.
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root/"pov/look/scripts"))
        from modules import horizon_data
        pack=json.loads((root/"pov/look/config/region_pack.json").read_bytes())
        ocean=horizon_data.city_cover(pack)
        if ocean is not None:
            with gzip.open(pack["city_records"]["elevation_eoel_gz"],"rb") as stream:
                header=stream.read(8)
                assert header[:4]==b"EOEL"
                metadata=json.loads(stream.read(int.from_bytes(header[4:],"little")))
            step=metadata["cellSize"]
            x0=metadata["originX"]+step*.5
            z0=metadata["originZ"]+step*.5
            col=np.rint((xyz[:,0]+origin[0]-x0)/step).astype(int)
            row=np.rint((origin[2]-xyz[:,1]-z0)/step).astype(int)
            valid=(col>=0)&(row>=0)&(col<ocean.marine.shape[1])&(row<ocean.marine.shape[0])
            marine=np.zeros(len(xyz),bool)
            marine[valid]=ocean.marine[row[valid],col[valid]]
            # The authoritative sea plane is in absolute game metres. Never
            # paint the land side of a surveyed cliff with water.
            marine &= abs(xyz[:,2].astype(float)+origin[1])<.001
            cover[marine]=80
    # Sort by each vertex's stable input id and delta code the millimetres.
    # Shared positions remain shared, including at sidewalk edges.
    points=np.rint(xyz.astype(float)*1000.).astype(np.int32)
    delta=np.diff(points,axis=0,prepend=np.zeros((1,3),np.int32))
    return dict(delta=delta.tolist(),cover=cover.tolist(),faces=np.column_stack((faces,materials)).tolist())

def coastal_finish(origin, seam):
    """Keep the exact classified faces. No raster or color expands across a curb."""
    records=seam.get("coastal_cover",{}).get("face_counts",{})
    if not any(records.values()):return {}
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"pov/look/scripts"))
    from modules.coastal_material import TINT
    near={};far=[]
    for name,total in records.items():
        if not total:continue
        obj=bpy.data.objects[name];mesh=obj.data
        attr=mesh.attributes["eo_coastal_tint"]
        assert attr.domain=="FACE"
        colors=read_array(attr.data,"vector",(len(mesh.polygons),3))
        codes=np.zeros(len(colors),np.uint8)
        for i,val in enumerate(TINT):
            codes[np.linalg.norm(colors-val,axis=1)<.001]=i
        selected,=np.nonzero(codes)
        assert len(selected)==total
        if name=="Distant_SF_Terrain":
            far.extend([[int(i),int(codes[i])]for i in selected]);continue
        xyz=positions(mesh)
        transform=np.array(obj.matrix_world)
        world=xyz @ transform[:3,:3].T + transform[:3,3]
        f=read_array(mesh.loops,"vertex_index",(len(mesh.polygons),3),np.int32)
        # The native terrain adapter adds world origin in double precision
        # and then stores float32 vertices. Elevation is deliberately free
        # to change when the renderer seats the terrain below the street.
        local=world[:,:2]*[1.,-1.]
        center=np.array([origin[0],origin[2]])
        runtime=(local+center).astype(np.float32).astype(float)-center
        mm=np.floor(runtime*1000.+.5).astype(np.int32)
        for i in selected:
            key=tuple(sorted((int(x),int(z))for x,z in mm[f[i]]))
            if len(set(key))<3:continue
            assert key not in near or near[key]==codes[i]
            near[key]=int(codes[i])
    return {"shore_near":sorted(near.items()),"shore_far":sorted(far)}

def cook(folder, output=None, hillside=False):
    bpy.ops.wm.open_mainfile(filepath=str(folder/"scene.blend"),load_ui=False)
    audit=json.loads((folder/"scene_audit.json").read_bytes())
    source=Path(audit["export_dir"])
    origin=json.loads((source/"metadata.json").read_bytes())["origin_game_xyz"]
    seam=audit["horizon"].get("ground_handoff",{})
    measured=bool(seam)
    if measured:
        assert seam["shared_corners"]>0 and seam["native_overlap_m2"]<.00001
        assert seam["max_gap_m2"]<.00001
    data=dict(version=1,origin=origin,**ground(origin,measured),buildings=silhouettes(),trees=canopy())
    if hillside:
        data["hillside"]=canopy(True)
        expected=audit["props_and_dressing"].get("skirt_hillside_trees",0)
        if len(data["hillside"])!=expected:raise ValueError(("missing hillside anchors",len(data["hillside"]),expected))
        print("HILLSIDE",folder.name,len(data["hillside"]),flush=True)
    if measured:
        data["seam"]="measured"
        data.update(coastal_finish(origin,seam))
        print("SHORE",folder.name,len(data.get("shore_near",[])),len(data.get("shore_far",[])))
    raw=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
    assert len(raw)<64*1024*1024
    target=folder if output is None else output/folder.name
    target.mkdir(parents=True,exist_ok=True)
    out=target/"horizon.eo.json.gz"
    compressed=gzip.compress(raw,compresslevel=5,mtime=0)
    out.write_bytes(compressed)
    print("COOK",folder.name,len(data["delta"]),len(data["faces"]),len(data["buildings"]),len(data["trees"]),len(compressed),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--output-dir",type=Path,help="Write sidecars under this folder instead of the saved scenes")
    parser.add_argument("--hillside",action="store_true")
    parser.add_argument("--device",choices=["CPU"],default="CPU")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    for folder in args.folders:
        cook(folder.resolve(),args.output_dir,args.hillside)

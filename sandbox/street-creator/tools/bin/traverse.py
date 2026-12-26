"""Measure walk body clearance and tree placement on the saved scene, in metres."""
from collections import Counter
from pathlib import Path
import math,bpy,sys,json,time
from mathutils import Vector
import mathutils.bvhtree as bvh
main=Path(__file__).resolve().parents[1]
folder=Path(bpy.data.filepath).parent
base=Path(json.loads((folder/"scene_audit.json").read_bytes())["export_dir"])
load=lambda name:json.loads((base/(name+".json")).read_bytes())
props={x["id"]:x for x in load("props")["props"]}
scene=bpy.context.scene
scene.frame_set(1)
dg=bpy.context.evaluated_depsgraph_get()
props_col=bpy.data.collections["04_Props_Vehicles_Trees"]
tree_records=[]
for ob in sorted(props_col.objects,key=lambda x:x.name):
    ref=ob.name.removeprefix("tree_")
    if not ref.startswith("tree_") or ref not in props or not ob.instance_collection:continue
    p=ob.location.copy()
    p.z+=.06
    max_z=max((ob.matrix_world@item.matrix_world@Vector(v)).z for item in ob.instance_collection.all_objects if item.type=="MESH" for v in item.bound_box)
    tree_records.append(dict(id=ref,pos_xyz=list(p),height_m=round(max_z-p.z,4)))
(folder/"placed_trees.json").write_text(json.dumps({"trees":tree_records},indent=1)+"\n")
print("TREES",len(tree_records),flush=True)
verts,faces=[],[]
for ob in scene.objects:
    if ob.type!="MESH" or not ob.name.lower().startswith(("street_sidewalk","street_driveway","halo_sidewalk","halo_driveway","street_curb_ramp","street_plaza")):continue
    m=ob.matrix_world
    offset=len(verts)
    verts.extend([m@v.co for v in ob.data.vertices])
    faces.extend([[offset+i for i in f.vertices] for f in ob.data.polygons])
if not verts:raise ValueError("Missing pedestrian mesh")
walk=bvh.BVHTree.FromPolygons(verts,faces,all_triangles=False)
CounterTags=Counter()
obstructions=[]
samples=0
up=Vector((0.,0.,1.))
# Cache each distinct prototype once and bin the visible instances by bounds.
# Scene-level ray_cast rebuilds a visibility index for every sample.
from collections import defaultdict
bins=defaultdict(list)
trees={}
broad=[]
for member in dg.object_instances:
    ob=member.object
    if ob.type!="MESH" or not ob.data or ob.hide_render:continue
    holder=member.parent if member.is_instance else ob
    if holder and holder.hide_render:continue
    title=holder.name if holder else ob.name
    if title.startswith(("Distant_SF_", "coastal_sward", "fw_groundcover","fw_tuft_")):continue
    transform=member.matrix_world.copy()
    corners=[transform@Vector(v) for v in ob.bound_box]
    x0,y0,z0=map(min,zip(*corners))
    x1,y1,z1=map(max,zip(*corners))
    inv=transform.inverted_safe()
    ray=inv.to_3x3()@up
    scale=ray.length
    if scale<1.e-7:continue
    # Evaluated object_instances are temporary. Store only the persistent
    # original name and a copied transform past this iterator step.
    item=title,ob.original.name,inv,ray.normalized(),scale,x0,x1,y0,y1,z0,z1
    if (x1-x0)*(y1-y0)>8000.:
        broad.append(item)
    else:
        for ix in range(math.floor(x0/5),math.floor(x1/5)+1):
            for iy in range(math.floor(y0/5),math.floor(y1/5)+1):
                bins[ix,iy].append(item)
def blocked(x,y,z):
    v=Vector((x,y,z+.075))
    closest=None
    for title,key,inv,ray,scale,x0,x1,y0,y1,z0,z1 in bins[math.floor(x/5),math.floor(y/5)]+broad:
        if x<x0 or x>x1 or y<y0 or y>y1 or z1<v.z or z0>v.z+1.91:continue
        if key not in trees:trees[key]=bvh.BVHTree.FromObject(bpy.data.objects[key],dg)
        d=trees[key].ray_cast(inv@v,ray,1.91*scale)[3]
        if d is not None and (closest is None or d/scale<closest[0]):
            closest=(d/scale,title)
    return closest

def check(x,y,z,name,dist,offset):
    global samples
    samples+=1
    closest=blocked(x,y,z)
    if closest:
        rise,title=closest
        loc=Vector((x,y,z+.075))+up*rise
        CounterTags[title]+=1
        obstructions.append(dict(route=name,object=title,s=round(dist,3),offset=offset,xyz=[round(k,3) for k in loc],height=round(loc.z-z,3)))
camera=load("camera_path")["frames"]
if "--width" in sys.argv:
    sys.path.insert(0,str(main/"bin"))
    from route_width import measure
    other=[];segments=[]
    for ob in scene.objects:
        if ob.type!="MESH" or not ob.name.lower().startswith(("street_gutter","street_asphalt","street_junction_pad","street_bike_lane")):continue
        n=len(other)
        other.extend([ob.matrix_world@v.co for v in ob.data.vertices])
        segments.extend([[n+i for i in f.vertices] for f in ob.data.polygons])
    road=bvh.BVHTree.FromPolygons(other,segments,all_triangles=False)
    measure(folder,camera,blocked,walk,road)
for j,f in enumerate(camera):
    x,y,z=f["foot_xyz"]
    prev=Vector(camera[max(0,j-2)]["foot_xyz"][:2])
    nxt=Vector(camera[min(len(camera)-1,j+2)]["foot_xyz"][:2])
    u=(nxt-prev).normalized()
    for off in (-.31,0.,.31):check(x-u.y*off,y+u.x*off,z,"camera",j+1,off)
print("WALK",len(camera),len(obstructions),CounterTags.most_common(8),flush=True)
for bid,approaches in load("frontage")["entrances"].items():
    for i,a in enumerate(approaches):
        s=0.
        for f,t in zip(a["axis"],a["axis"][1:]):
            u=Vector(t)-Vector(f)
            run=u.length
            if run<.001:continue
            u.normalize()
            count=max(1,math.ceil(run/.16))
            for k in range(count+1):
                along=run*k/count
                if s+along<.255:continue
                x,y=Vector(f)+u*along
                for w in (-.53,-.27,0.,.27,.53):
                    q=Vector((x-w*u.y,y+w*u.x,120.))
                    loc=walk.ray_cast(q,-up,240.)[0]
                    if loc:check(loc.x,loc.y,loc.z,f"{bid}:{i}",along+s,w)
            s+=run
out={"samples":samples,"walk_samples":len(camera)*3,"trees":len(tree_records),"obstructions":obstructions}
(folder/"body_probes.json").write_text(json.dumps(out,indent=1))
print("PROBED",folder.parent.name,folder.name,samples,len(obstructions),CounterTags.most_common(12),flush=True)

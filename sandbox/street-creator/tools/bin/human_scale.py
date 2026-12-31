"""Optional stills only. Stand a verified, posed Rocketbox adult on the actual pavement."""
from pathlib import Path
import sys,os,math,json,hashlib
import bpy
from mathutils import Vector,Matrix

root=Path(__file__).resolve().parents[1]
args=sys.argv[sys.argv.index('--')+1:]
batch,site,shot,quality,width,output,clip,fr,px,py,z0,yaw,real_h,*device=args
if device not in ([],['--device','CPU']):raise ValueError('Scale photography uses CPU')
px,py,z0,yaw,real_h=map(float,(px,py,z0,yaw,real_h))
manifest=json.loads((root/'native/assets/rocketbox-motions-manifest.json').read_text())
source=next(x for x in manifest['files']if Path(x['path']).stem==clip)
glb=Path(os.environ.get("EO_PEOPLE_MOTIONS_ROOT",Path(__file__).resolve().parents[1]/'creator/external/people-motions'))/source['path']
assert hashlib.sha256(glb.read_bytes()).hexdigest()==source['sha256']
scene=bpy.context.scene
frame=scene.frame_current
existing=set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=str(glb),import_pack_images=True)
models=[o for o in bpy.data.objects if o not in existing]
arm=next(o for o in models if o.type=='ARMATURE')
scene.frame_set(int(fr))
deps=bpy.context.evaluated_depsgraph_get()
body=next(o for o in models if o.type=='MESH').evaluated_get(deps)
skin=body.to_mesh(preserve_all_data_layers=True,depsgraph=deps)
def joint(side,b):
    return arm.matrix_world@arm.pose.bones['Bip01 '+side+' '+b].head
toes=[joint(s,'Toe0') for s in 'LR']
feet=[joint(s,'Foot') for s in 'LR']
stand=(toes[0]+toes[1]+feet[0]+feet[1])*.25
forward=toes[0]+toes[1]-feet[0]-feet[1]
points=[body.matrix_world@v.co for v in skin.vertices]
lo=min(v.z for v in points);hi=max(v.z for v in points)
scale=real_h/(hi-lo)
center=Vector((stand.x,stand.y,lo))
target=Vector((px,py,0.))
pivot=Matrix.Translation(target)@Matrix.Rotation(math.radians(yaw)-math.atan2(forward.y,forward.x),4,'Z')@Matrix.Scale(scale,4)@Matrix.Translation(-center)
bv=[pivot@v for v in points]
saved=skin.copy()
body.to_mesh_clear()
for o in models:bpy.data.objects.remove(o,do_unlink=True)
scene.frame_set(frame)
deps=bpy.context.evaluated_depsgraph_get()
soles=[[],[]]
for raw,local in zip(points,bv):
    if local.z>.115:continue
    start=local+Vector((0.,0.,z0+.62))
    ok,hit,nrm,_,obj,_=scene.ray_cast(deps,start,Vector((0.,0.,-1.)),distance=1.8)
    if not ok or not obj.name.startswith(('street_sidewalk','halo_sidewalk','street_plaza','street_curb_ramp')):
        raise RuntimeError('Non-walkable surface under sole '+str(obj and obj.name))
    delta=hit.z-local.z
    side=min((0,1),key=lambda i:(raw-toes[i]).length+(raw-feet[i]).length)
    soles[side].append(delta)
print("POSE",clip,lo,hi,[tuple(pivot@v) for v in toes], [len(u) for u in soles],flush=True)
if not all(soles):raise RuntimeError("Pose has a raised foot, choose a planted sample")
contact=[max(group)for group in soles]
print('SCALE',len(points),'height before',hi-lo,'height after',real_h,'foot base',contact, 'position', (px,py,z0),flush=True)
if abs(contact[0]-contact[1])>.018:
    raise RuntimeError('Feet do not land together')
for v,p in zip(saved.vertices,bv):
    v.co=p+Vector((0.,0.,max(contact)-.001))
saved.update()
person=bpy.data.objects.new('Rocketbox street scale',saved)
scene.collection.objects.link(person)
out=root/'render'/output/site
out.mkdir(exist_ok=True,parents=True)
(out/(shot+'.scale.json')).write_text(json.dumps(dict(height_m=real_h,meters_above_ground=[max(contact)-v for v in contact],base=[px,py,max(contact)],credit=manifest['credit'],sha256=source['sha256'],sample=int(fr),motion=clip,yaw_degrees=yaw,scene=batch,position=[px,py,z0]),indent=2))
sys.argv=['scale']+(['--verge-in-still'] if os.environ.get('STILL_GROUND_COVER')=='1' else [])+['--',batch,site,shot,quality,width,output]
exec(compile((root/'bin/details.py').read_bytes(),'details.py','exec'))

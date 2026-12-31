"""Render fixed eye-level comparison and approach cameras. Never change the recorded walk."""
import bpy,sys,json,math,time,os
from pathlib import Path
from mathutils import Vector, Euler
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pov/look/scripts'))
import lighting_camera as lc
batch,site,shots,quality,width,output,*device=sys.argv[sys.argv.index('--')+1:]
if device not in ([], ["--device","CPU"]):
    raise ValueError("detail captures expect CPU")
dest=root/'render'/batch/site
dst=root/'render'/output/site
dst.mkdir(exist_ok=True,parents=True)
a=json.loads((dest/'scene_audit.json').read_bytes())
p=Path(a['export_dir'])
read=lambda f:json.loads((p/(f+'.json')).read_bytes())
sc=bpy.context.scene
sc.frame_set(1)
cam=sc.camera
cam.animation_data_clear()
base=cam.data.lens
lc.setup_cycles_and_agx(sc,device="CPU",samples=int(quality),adaptive_threshold=.04,
                        exposure=-2.52,width=int(width),height=round(int(width)*9/16),
                        motion_blur=False,cpu_threads=10)
sc.render.use_compositing=False
dg=bpy.context.evaluated_depsgraph_get()
def foot(x,y,fallback):
    v=Vector((x,y,fallback+1.65))
    for _ in range(20):
        ok,at,normal,fi,obj,m=sc.ray_cast(dg,v,Vector((0,0,-1)),distance=5.)
        if not ok:break
        if obj.name.startswith(('street_','halo_','terrain_')):return at.z
        v=at-Vector((0,0,.025))
    return fallback
reference=os.environ.get("EO_POSES")
anchors={}
if reference:
    path=Path(reference)
    assert path.is_file() and path.parent.name==site
    anchors=json.loads(path.read_bytes())
poses={}
for shot in shots.split(','):
 code=shot.split('_')
 cam.data.lens=base
 if reference:
    a=anchors[shot]
    sc.frame_set(int(shot.rsplit('-',1)[1]) if shot.startswith('frame') else 1)
    cam.location=a['eye']
    cam.rotation_euler=Euler(a['euler'],'XYZ')
    cam.data.lens=a['lens']
 elif shot.startswith('frame'):
    label,frame=shot[5:].split('-')
    f=json.loads((root/'check'/label/site/'camera_path.json').read_bytes())['frames'][int(frame)-1]
    sc.frame_set(int(frame))
    cam.location=f['eye_xyz']
    cam.rotation_euler=Euler(f['euler_xyz_rad'],'XYZ')
 else:
    if shot.startswith(('plate','marker')):
        pid='S'+code[0][5:] if shot.startswith('plate') else code[0][6:]
        support=next(v for v in read('props')['props'] if any(x['id']==pid for x in v.get('plates',[])))
        bill=next(x for x in support['plates']if x['id']==pid)
        forward=Vector((*bill['face'],0.));side=Vector([-forward.y,forward.x,0])
        start=Vector(support['pos_xyz'])
        if support.get("mast_attachment"):
            mount=support["mast_attachment"]
            start=Vector(mount["beam_xyz"])+forward*mount["face_offset_m"]
            start.z=support['pos_xyz'][2]
        eye=start+forward*float(code[1])+side*float(code[2])
        target=start+Vector([0,0,bill['center_m']-.37]);cam.data.lens=float(code[3])
    elif shot.startswith('door'):
        bid=code[0][4:].replace('~','_')
        ent=next(o for o in a['buildings']['frontages'][bid]['openings']if o['kind']!='garage')
        forward=Vector((*ent['out'],0.));side=Vector([-forward.y,forward.x,0])
        start=Vector(ent['at'])
        eye=start+forward*float(code[1])+side*float(code[2])
        target=start+Vector([0,0,float(code[4])])+forward*float(code[5]);cam.data.lens=float(code[3])
    else:
        h=list(map(float,code[1:]))
        eye=Vector(h[:3]); target=Vector(h[3:6]);cam.data.lens=h[6]
    eye.z=foot(eye.x,eye.y,eye.z)+1.6
    cam.location=eye;cam.rotation_euler=(target-eye).normalized().to_track_quat('-Z','Y').to_euler('XYZ')
 bpy.context.view_layer.update()
 if "--verge-in-still" in sys.argv[:sys.argv.index("--")]:
    assert len(shots.split(','))==1
    from modules import footpath_verge
    summary=footpath_verge.apply(sc,cam,dest)
    (dst/(shot+".verge.json")).write_text(json.dumps(summary,indent=2))
    bpy.context.view_layer.update()
 poses[shot]=dict(eye=list(cam.location),euler=list(cam.rotation_euler),lens=cam.data.lens)
 if reference:assert poses[shot]==anchors[shot],(shot,poses[shot],anchors[shot])
 (dst/'poses.json').write_text(json.dumps(poses))
 sc.render.filepath=str(dst/(shot+".png"))
 ts=time.monotonic()
 bpy.ops.render.render(write_still=True)
 print('RENDERED',shot,round(time.monotonic()-ts,2),flush=True)

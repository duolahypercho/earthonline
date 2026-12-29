"""CPU-only Cycles review renders: grey floor, neutral sky, one soft sun."""
import bpy, math
from mathutils import Vector

def world_bbox(objs):
    pts=[o.matrix_world@v.co for o in objs if o.type=='MESH' for v in o.data.vertices]
    return (Vector([min(p[k] for p in pts) for k in range(3)]), Vector([max(p[k] for p in pts) for k in range(3)]))

def setup(samples=24):
    sc=bpy.context.scene
    sc.render.engine='CYCLES'; sc.cycles.device='CPU'
    sc.cycles.samples=samples; sc.cycles.use_denoising=True
    sc.render.threads_mode='FIXED'; sc.render.threads=6
    sc.view_settings.view_transform='AgX'
    w=bpy.data.worlds.new('sky'); sc.world=w; w.use_nodes=True
    bg=w.node_tree.nodes['Background']; bg.inputs[0].default_value=(0.75,0.77,0.8,1); bg.inputs[1].default_value=0.85
    sun=bpy.data.lights.new('sun','SUN'); sun.energy=2.0; sun.angle=math.radians(8)
    o=bpy.data.objects.new('sun',sun); sc.collection.objects.link(o); o.rotation_euler=(math.radians(45),0,math.radians(30))
    me=bpy.data.meshes.new('floor'); me.from_pydata([(-8,-8,0),(8,-8,0),(8,8,0),(-8,8,0)],[],[(0,1,2,3)])
    fm=bpy.data.materials.new('floorgrey'); fm.use_nodes=True
    b=fm.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(0.18,0.18,0.18,1); b.inputs['Roughness'].default_value=0.9
    me.materials.append(fm)
    f=bpy.data.objects.new('floor',me); sc.collection.objects.link(f); return f

def shot(path,target,eye,fov_deg=40,res=(640,640)):
    sc=bpy.context.scene
    cam=bpy.data.cameras.new('c'); cam.angle=math.radians(fov_deg); cam.clip_start=0.02
    o=bpy.data.objects.new('c',cam); sc.collection.objects.link(o); o.location=eye
    o.rotation_euler=(Vector(target)-Vector(eye)).to_track_quat('-Z','Y').to_euler()
    sc.camera=o; sc.render.resolution_x,sc.render.resolution_y=res
    sc.render.filepath=path; bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(o)

def views(lo,hi,prefix):
    """eye level (eye 1.6 m, standing back) and 0.5 m from the front-top corner."""
    c=(lo+hi)/2; size=max(hi-lo)
    d=max(1.0,size*1.7)
    az=math.radians(-55)  # front is -Y
    eye=Vector((c.x+d*math.cos(az),c.y+d*math.sin(az),1.6))
    fov=2*math.degrees(math.atan(size*0.95/(eye-c).length))
    shot(prefix+'_eye.png',c,eye,max(fov,18))
    # 0.5 m from a point on the item near its top front
    p=Vector((c.x+(hi.x-lo.x)*0.15,lo.y,lo.z+(hi.z-lo.z)*0.72))
    dirv=Vector((0.45,-0.75,0.5)).normalized()
    shot(prefix+'_near.png',p,p+dirv*0.5,50)

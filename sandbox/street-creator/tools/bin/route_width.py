"""Contiguous safe pavement beside each footfall in the fully assembled scene.
Report extra width independently of the camera body and entry tests.
"""
import json, math
from collections import Counter
from mathutils import Vector

def measure(folder,camera,blocked,walk,road):
    counts=Counter()
    misses=[]; samples=[]; ramps=[];ordinary=[];cross=[];unresolved=[]
    for j,f in enumerate(camera):
        if f['surface_tag'] not in ('sidewalk','curb_ramp','plaza','driveway_apron'):continue
        x,y,z=f['foot_xyz']
        start=Vector(camera[max(0,j-2)]['foot_xyz'][:2])
        end=Vector(camera[min(j+2,len(camera)-1)]['foot_xyz'][:2])
        direction=(end-start).normalized()
        def bound(delta,join=False):
            prev=0.
            def free(t):
                xx=x-delta*direction.y*t;yy=y+delta*direction.x*t
                hit=walk.ray_cast(Vector((xx,yy,z+.35)),Vector((0,0,-1)),.70)[0]
                if hit is None and join:
                    hit=road.ray_cast(Vector((xx,yy,z+.35)),Vector((0,0,-1)),.70)[0]
                if hit is None:return "edge"
                if abs(hit.z-z)>.025+.125*t:return "step"
                body=blocked(xx,yy,hit.z)
                if body:return body[1]
                return None
            for i in range(1,25):
                stop=i*.055
                why=free(stop)
                if why is not None:
                    for _ in range(16):
                        m=(prev+stop)/2
                        if free(m):stop=m
                        else:prev=m
                    return prev,why
                prev=stop
            return prev,"clear"
        l,lb=bound(-1);r,rb=bound(1)
        w=l+r
        samples.append((w,j+1))
        # Measure the apron and the adjoining crosswalk twice. The first
        # measure excludes all street triangles even at a skewed seam.
        if f['surface_tag']=='curb_ramp':
            ramps.append((w,j+1))
            l2,lb2=bound(-1,True);r2,rb2=bound(1,True)
            cross.append((l2+r2,j+1))
            if l2+r2<1.219:
                unresolved.append([j+1,l2+r2,lb2,rb2])
        else:ordinary.append((w,j+1))
        if w<1.219:
            counts[lb,rb]+=1
            misses.append([j+1,f['surface_tag'],round(w,4),round(l,4),round(r,4),lb,rb])
    result=dict(samples=len(samples),min_clear=min(samples),under_1_219_m=len(misses),misses=misses)
    result.update(sidewalk_n=len(ordinary),sidewalk_clear_m=min(ordinary,default=None),
                  ramp_n=len(ramps),ramp_with_crossing_m=min(cross,default=None),crossing_under=unresolved)
    print('WIDTH',folder.name,len(samples),'pavement',min(ordinary,default=None),
          'apron only',min(ramps,default=None),'with crossing',min(cross,default=None),
          'under',len(misses),len(unresolved),counts.most_common(3),flush=True)
    (folder/'walk_width.json').write_text(json.dumps(result,indent=1))

"""Fine, low growing grass on the exposed soil alongside the walk."""
import math
import random
import bpy
from mathutils import Vector


def dress(col, terrain, roads, facades, path, material, *, trail=False):
    if terrain is None or not path:return 0
    # Work in square metres. Keep the same blade groups when a viewing region moves.
    cells={}
    radius=3 if trail else 12
    for x,y in (path if trail else path[::35]):
        for i in range(math.floor(x)-radius,math.floor(x)+radius+1):
            for j in range(math.floor(y)-radius,math.floor(y)+radius+1):
                d=(i+.5-x)**2+(j+.5-y)**2
                if d<radius*radius:cells[i,j]=min(d,cells.get((i,j),144.))
    down=Vector((0.,0.,-1.))
    verts,faces=[],[]
    for (i,j),distance in sorted(cells.items(),key=lambda p:p[1]):
        if len(faces)>(92000 if trail else 140000): break
        rng=random.Random((i*92837111)^(j*689287499))
        # Vary soil cover by neighbourhood, skipping bare spots between clumps.
        richness=.5+.24*math.sin(i*1.12+j*.83)+.17*math.cos(.8*i-1.37*j)+rng.random()*.16
        if trail:
            n=int((24 if distance<1.45 else 8 if distance<3.5 else 2)*richness)
        else:
            n=int((58 if distance<25 else 27 if distance<64 else 9)*richness)
        for _ in range(n):
            x,y=i+rng.random(),j+rng.random()
            ray=Vector((x,y,160.))
            if roads and roads.ray_cast(ray,down,320.)[0] is not None: continue
            if facades and facades.ray_cast(ray,down,320.)[0] is not None: continue
            p,nrm,_,_=terrain.ray_cast(ray,down,320.)
            if p is None or abs(nrm.z)<.77:continue
            if roads:
                q=roads.find_nearest(p,1.5)[0]
                if q is not None and math.hypot(q.x-x,q.y-y)<.115: continue
            if facades and facades.find_nearest(p,.15)[0] is not None: continue
            length=rng.uniform(.036,.107)*(.65+richness*.52)
            for k in range(rng.randint(4,9)):
                angle=rng.random()*math.tau
                u,v=math.cos(angle),math.sin(angle)
                span=.025*rng.random()
                h=length*rng.uniform(.6,1.15)
                lean=rng.uniform(.16,.74)*h
                w=rng.uniform(.002,.005)
                ax,ay=x+u*span,y+v*span
                az=p.z-.011-span*(u*nrm.x+v*nrm.y)/nrm.z
                offset=len(verts)
                verts.extend(((ax-v*w,ay+u*w,az),(ax+v*w,ay-u*w,az),
                    (ax+u*lean*.32-v*w*.58,ay+v*lean*.32+u*w*.58,az+h*.72),
                    (ax+u*lean*.32+v*w*.58,ay+v*lean*.32-u*w*.58,az+h*.72),
                    (ax+u*lean+.08*h,ay+v*lean,az+h)))
                faces.extend(((offset,offset+1,offset+3,offset+2),(offset+2,offset+3,offset+4)))
    if not verts:return 0
    label="trail_sward" if trail else "coastal_sward"
    mesh=bpy.data.meshes.new(label)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    coords=((0.,0.),(1.,0.),(0.,.64),(1.,.64),(.5,1.))
    uv=mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set('uv',[val for loop in mesh.loops for val in coords[loop.vertex_index%5]])
    mesh.polygons.foreach_set('use_smooth',[True]*len(mesh.polygons))
    mesh.materials.append(material())
    col.objects.link(bpy.data.objects.new(label,mesh))
    return len(verts)//5

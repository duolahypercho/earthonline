"""Keep the engineered path clear, with worn soil and short grass at its edges."""
from collections import defaultdict
import math

import numpy as np

FIELD = "trail_margin_m"
UNPAVED = {"compacted","gravel"}


def perimeter(groups, objects):
    # Work in local metric space and join duplicate exported corners across
    # tile cuts and the street/context split. Never weather a tile seam.
    mats = {o.name.split(".")[0]:o.matrix_world for o in objects}
    edges = defaultdict(list)
    faces = []
    for name, mesh, token, indices in groups:
        if token not in UNPAVED:
            continue
        world = mats[name]
        for i in indices:
            face = mesh.polygons[i]
            v = np.array([tuple(world @ mesh.vertices[j].co) for j in face.vertices])
            faces.append((mesh,face,v))
            for k, a in enumerate(v):
                b, opposite = v[k-1],v[k-2]
                key=tuple(sorted((tuple(np.round(a,3)),tuple(np.round(b,3)))))
                edges[key].append((a,b,opposite))
    if not faces:
        return []
    segments = np.array([v[0] for v in edges.values() if len(v)==1])
    if not len(segments):
        raise ValueError("Unpaved path without boundary")
    a,b,other=segments.transpose((1,0,2))
    side=b[:,:2]-a[:,:2]
    l2=(side*side).sum(axis=1)
    use=l2>.005**2
    l2,side,a,other=l2[use],side[use],a[use],other[use]
    normal=np.column_stack((-side[:,1],side[:,0])) / np.sqrt(l2[:,None])
    normal*=np.where(((other[:,:2]-a[:,:2])*normal).sum(axis=1)<0,-1.,1.)[:,None]
    arrays={}
    for mesh,poly,v in faces:
        key=mesh.name
        if key not in arrays:
            arrays[key]=(mesh,np.full((len(mesh.loops),3),4.,np.float32))
        distances=arrays[key][1]
        mid=v.mean(axis=0)
        dv=mid[None,:2]-a[:,:2]
        t=np.clip((dv*side).sum(axis=1)/l2,0,1)
        delta=dv-side*t[:,None]
        ds=(delta*delta).sum(axis=1)
        ds[np.abs(mid[2]-a[:,2])>1.5]=np.inf
        near=int(ds.argmin())
        if ds[near]>2.5**2:
            continue
        for axis in range(2):
            n=normal[near]
            d=(v[:,:2]-a[near,:2])@n
            # A folded corner can be on the continuation of a segment.
            # Do not project the edge through the far side of the bend.
            if d.min()>=-.05:
                distances[list(poly.loop_indices),axis]=np.maximum(0.,d)
            ds[(normal@n)>-.72]=np.inf
            near=int(ds.argmin())
            if ds[near]>2.7**2:break
    for mesh,values in arrays.values():
        attr=mesh.attributes.get(FIELD) or mesh.attributes.new(FIELD,'FLOAT_VECTOR','CORNER')
        attr.data.foreach_set('vector',values.ravel())
    result=[]
    for k in range(len(side)):
        n=max(1,math.ceil(math.sqrt(l2[k])))
        for j in range(n):
            p=a[k,:2]+side[k]*((j+.5)/n)
            result.append(tuple(p))
    return result


def wear(nt,base):
    # Feather a little of the surrounding organic soil into the aggregate.
    # Use world metres, not a fixed fraction of the walking width.
    import pbr_materials as pbr
    attr=nt.nodes.new('ShaderNodeAttribute')
    attr.attribute_name=FIELD
    sep=nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(attr.outputs['Vector'],sep.inputs[0])
    def op(kind,x,y):
        n=nt.nodes.new('ShaderNodeMath')
        n.operation=kind
        for k,value in enumerate((x,y)):
            if isinstance(value,float):n.inputs[k].default_value=value
            else:nt.links.new(value,n.inputs[k])
        return n.outputs[0]
    d=op('MINIMUM',sep.outputs[0],sep.outputs[1])
    coords=nt.nodes.new('ShaderNodeNewGeometry')
    noise=nt.nodes.new('ShaderNodeTexNoise')
    nt.links.new(coords.outputs['Position'],noise.inputs['Vector'])
    noise.inputs['Scale'].default_value=3.4
    noise.inputs['Roughness'].default_value=.71
    noise.inputs['Detail'].default_value=4.
    width=op('SUBTRACT',op('MULTIPLY',noise.outputs['Fac'],.45),.088)
    w=op('MULTIPLY',op('SUBTRACT',width,d),9.)
    mix=pbr._mix_rgba(nt,'MULTIPLY',1.)
    nt.links.new(w,mix.inputs['Factor'])
    nt.links.new(base,mix.inputs['A'])
    mix.inputs['B'].default_value=(.37,.42,.29,1.)
    return mix.outputs['Result']


def vegetation(col,edges,streets,skirts,walk):
    if not edges:
        return 0
    import bpy
    import props_and_dressing as dressing
    from modules import edge_grass, foliage_and_wells as plants
    # Avoid duplicating the camera-adjacent sward. This pass is for the
    # outer sections of surveyed paths, where the existing pass ends.
    path=[(x,y) for x,y in edges if not any((x-p)**2+(y-q)**2<15**2 for p,q in walk[::35])]
    if not path:return 0
    roads=dressing.build_street_bvh(streets)
    buildings=bpy.data.collections.get("03_Buildings_Stage2")
    lots=([o for o in buildings.all_objects if o.type=='MESH'] if buildings else [])
    lots.extend([o for o in bpy.data.objects if o.name.startswith('Distant_SF_Buildings')])
    if buildings: lots=[o for o in lots if not o.hide_render]
    soil=dressing.build_street_bvh(skirts)
    facades=dressing.build_street_bvh(lots)
    if soil is None or roads is None:
        return 0
    group=bpy.data.collections.get("_STAGE2_PROTOTYPES")
    if group is not None:
        _clumps(plants,group,col,soil,facades,roads,path)
    return edge_grass.dress(col,soil,roads,facades,path,plants._build_sf_bunchgrass_material,trail=True)


def _clumps(plants,group,col,soil,facades,roads,path):
    # Small tufts and occasional shrubs on a cut bank. Keep the complete
    # plant clear of paving and masonry, even where the hill is steep.
    import random
    from mathutils import Vector
    kinds=(
        ("tuft",plants._get_sf_bunchgrass_prototype(group),.39),
        ("groundcover",plants._get_sf_groundcover_prototype(group),.73),
        ("shrub",plants._get_sf_shrub_prototype("coastal",group),1.15))
    down=Vector((0.,0.,-1.))
    buckets=defaultdict(list)
    count=0
    seeds=[((round(x*101)*92837111)^(round(y*101)*689287499),x,y) for x,y in path]
    random.Random(117).shuffle(seeds)
    for seed,x,y in seeds:
        r=random.Random(seed)
        wave=math.sin(x*.82-y*.51)*math.cos(x*.22+y*.53)
        if r.random()>.35+.43*wave:continue
        u=r.random()*math.tau
        d=r.uniform(.52,3.7)
        x+=d*math.cos(u)
        y+=d*math.sin(u)
        kind=r.choices([0,1,2],[65,27,8])[0]
        for j in range(r.randint(2,6)):
            if count>=1080:return
            a=x+r.uniform(-.85,.85)
            b=y+r.uniform(-.85,.85)
            start=Vector((a,b,200.))
            p,normal,_,_=soil.ray_cast(start,down,400.)
            if p is None or abs(normal.z)<.78 or abs(normal.z)>.9995:continue
            tag,proto,rad=kinds[kind if not j else 0]
            s=r.uniform(.52,1.06) if not j else r.uniform(.28,.72)
            clear=rad*s+.10
            if roads.ray_cast(start,down,400.)[0] is not None:continue
            if roads.find_nearest(p,clear*1.20)[0] is not None:continue
            if facades and (facades.ray_cast(start,down,400.)[0] is not None or
                            facades.find_nearest(p,clear+.28)[0] is not None):continue
            i,k=math.floor(a),math.floor(b)
            if any((a-aa)**2+(b-bb)**2 < (.58*(clear+c))**2
                   for t in range(i-1,i+2) for v in range(k-1,k+2)
                   for aa,bb,c in buckets.get((t,v),())):continue
            if normal.z<0:normal=-normal
            plants._spawn_collection_instance(
                f"fw_{tag}_trail_{count:04}",proto,col,p-Vector((0.,0.,.014)),
                plants._slope_aligned_euler(normal,r.random()*math.tau),
                (s,s,s*r.uniform(.8,1.13)))
            buckets[i,k].append((a,b,clear))
            count+=1

import bpy, sys, os, bmesh
from mathutils import Vector
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=ROOT+'/generated/raw/couch/couch.glb')
for o in bpy.data.objects:
    if o.type!='MESH': print(o.type,o.name); continue
    me=o.data
    print(o.name, len(me.vertices), len(me.polygons), [m.name for m in me.materials], [u.name for u in me.uv_layers], o.matrix_world)
    p=[o.matrix_world@Vector(c) for c in o.bound_box]
    print([min(q[i] for q in p) for i in range(3)],[max(q[i] for q in p) for i in range(3)])
    bm=bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-6)
    print('welded',len(bm.verts),'boundary',sum(1 for e in bm.edges if len(e.link_faces)==1),'nonman',sum(1 for e in bm.edges if len(e.link_faces)>2))
    seen=set(); comps=[]
    for v in bm.verts:
        if v in seen: continue
        st=[v]; seen.add(v); n=0
        while st:
            a=st.pop(); n+=1
            for e in a.link_edges:
                b=e.other_vert(a)
                if b not in seen: seen.add(b); st.append(b)
        comps.append(n)
    print('components',len(comps),sorted(comps,reverse=True)[:20])
for i in bpy.data.images: print(i.name,tuple(i.size))

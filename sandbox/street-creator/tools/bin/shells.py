"""Inspect saved, triangulated background geometry after its actual LOD step."""
import json,sys,bpy,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for scene in sys.argv[sys.argv.index('--')+1:]:
    here=root/'render'/scene
    bpy.ops.wm.open_mainfile(filepath=str(here/"scene.blend"),load_ui=False)
    obj=bpy.data.objects['Distant_SF_Buildings']
    d=obj.data
    verts=np.empty(len(d.vertices)*3,np.float32)
    d.vertices.foreach_get('co',verts)
    pos=verts.reshape(-1,3)
    sizes=np.empty(len(d.polygons),np.int32)
    d.polygons.foreach_get('loop_total',sizes)
    offset=sizes.cumsum()-sizes
    indices=np.empty(len(d.loops),np.int32)
    d.loops.foreach_get('vertex_index',indices)
    quad=pos[indices[offset[sizes==4,None]+np.arange(4)[None,:]]]
    walls=quad[(np.ptp(quad[:,:,2],axis=1)>14.)]
    parts=[]
    gaps=[]
    for a,b,c,e in walls:
        if abs(a[2]-b[2])>.01 or abs(a[2]-c[2])<10 or min(np.linalg.norm(a[:2]-e[:2]),np.linalg.norm(a[:2]-c[:2]))>.01:
            continue
        if not parts or np.linalg.norm(parts[-1][-1]-a[:2])>.002 or np.linalg.norm(parts[-1][0]-parts[-1][-1])<.00005:
            parts.append([a[:2]])
        parts[-1].append(b[:2])
    out=[]
    for loop in parts:
        if min(np.linalg.norm(x) for x in loop)>315: continue
        if len(loop)<4 or np.linalg.norm(loop[0]-loop[-1])>.002:
            gaps.append([len(loop),float(np.linalg.norm(loop[0]-loop[-1]))])
        else:
            out.append(np.asarray(loop[:-1],float).tolist())
    print("WALLS",scene,len(walls),len(out),len(gaps),gaps[:3],flush=True)
    (here/'rendered_walls.json').write_text(json.dumps(dict(loops=out,gaps=gaps),separators=(',',':')))

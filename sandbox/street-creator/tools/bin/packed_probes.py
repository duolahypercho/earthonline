"""Samples on the visible crown of each rail and through the boarding route.
Demand a matching surface in the native renderer after packing and tile splitting.
"""
import json,sys
from pathlib import Path
import numpy as np
from spatial import root, load_glb_meshes
from boarding_qa import check

def probes(p):
    d=json.loads((p/'metadata.json').read_bytes())
    ox,oy,oz=d['origin_game_xyz']
    boarding=check(p)
    points=json.loads((p/'boarding_probes.json').read_bytes()) if boarding else []
    nwalk=len(points)
    for m in load_glb_meshes(p/'street.glb').values():
        if m['tag']!='rail':continue
        faces=m['pos'][m['tris']].astype(np.float64)
        cent=faces.mean(axis=1)
        uv=m['uv'][m['tris']][:,:,1]
        # Avoid sub-millimetre raster clip triangles. Full line continuity is
        # tested against the source separately, even for the tiniest sliver.
        area=np.abs(np.linalg.det(faces[:,1:,:2]-faces[:,:1,:2]))
        candidates=(uv.max(axis=1)<=.5001)&(area>0.001)&(np.linalg.norm(cent[:,:2],axis=1)<d['radius_m'])
        for x,y,z in cent[candidates]:
            points.append(["rail",[ox+x,oy+z,oz-y]])
    (p/'surface_probes.json').write_text(json.dumps(points))
    print(p.name,'crown contacts',len(points)-nwalk,'boarding samples',nwalk)
    return all(v['all_pass'] for v in boarding)
if __name__=='__main__':
    sys.exit(not all(probes(p) for p in sorted((root/'check'/sys.argv[1]).glob('place_??'))))

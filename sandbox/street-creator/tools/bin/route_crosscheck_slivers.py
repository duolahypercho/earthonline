"""Physical triangulation audit on exported sidewalk patches.
Keep the common edge's endpoints and all surveyed boundary vertices.
"""
import sys
from pathlib import Path
import numpy as np
from spatial import load_glb_meshes
from route_crosscheck_heel import folds


def examine(label,site):
    folder=Path(__file__).resolve().parents[1]/"check"/label/f"place_{site:02}"
    mesh=next(mesh for mesh in load_glb_meshes(folder/"street.glb").values() if mesh["tag"]=="sidewalk")
    pos=mesh["pos"]
    tri=mesh["tris"]
    pts,rev=np.unique(pos,axis=0,return_inverse=True)
    idx=rev.ravel()[tri]
    t=pts[idx]
    edges=np.linalg.norm(t[:,[1,2,0],:2]-t[:,:,:2],axis=2)
    w=np.argmax(edges,axis=1)
    diff=t[:,1:,:2]-t[:,0:1,:2]
    area=np.abs(diff[:,0,0]*diff[:,1,1]-diff[:,0,1]*diff[:,1,0])
    thin=np.where(area<.0005*edges.max(axis=1))[0]
    slivers={}
    shared=set()
    key=lambda a,b:tuple(sorted((a,b)))
    for face in thin:
        x,y,z=np.roll(idx[face],-w[face])
        k=key(x,y)
        if k in slivers:shared.add(k)
        slivers[k]=(face,z)
    supports={}
    for face,row in enumerate(idx):
        for x,y,z in [row,np.roll(row,-1),np.roll(row,-2)]:
            k=key(x,y)
            if k not in slivers or slivers[k][0]==face:continue
            if k in supports:shared.add(k)
            supports[k]=(face,x,y,z)
    before=folds(pts,idx)
    used=set()
    changed=[]
    for k,(host,a,b,tip) in supports.items():
        chord=pts[b,:2]-pts[a,:2]
        if k in shared or host in thin or host in used or np.linalg.norm(chord)<1.:continue
        chain=[a]
        stack=[(a,b)]
        faces=[host]
        valid=True
        while stack:
            x,y=stack.pop()
            p=key(x,y)
            if p in slivers:
                face,z=slivers[p]
                if p in shared or face in used or face in faces:valid=False;break
                faces.append(face)
                stack.extend([(z,y),(x,z)])
            else:chain.append(y)
        if not valid:continue
        relative=pts[chain,:2]-pts[a,:2]
        order=relative@chord
        if np.any(np.diff(order)<=0):continue
        if np.max(np.abs(chord[0]*relative[:,1]-chord[1]*relative[:,0]))>.0005*np.linalg.norm(chord):continue
        candidate=np.column_stack([chain[:-1],chain[1:],np.full(len(faces),tip)])
        f=pts[candidate]
        turn=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])[:,2]
        if np.any(turn*turn[0]<=0):continue
        idx[faces]=candidate
        used.update(faces)
        changed.append(faces)
    after=folds(pts,idx)
    print(label,site,"fans",len(changed),"old",list(before),"new",list(after),"changed",[[int(i)for i in group] for group in changed if set(group)&set(before)])
    if len(before) and any(v in used for v in before):
        print("resolution",np.round(pts[idx[before]],5).tolist())


if __name__=="__main__":
    for s in sys.argv[2:]:examine(sys.argv[1],int(s))
    print("DONE")

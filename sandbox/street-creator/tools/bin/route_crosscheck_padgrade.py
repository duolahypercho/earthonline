from collections import defaultdict
import sys,json
import numpy as np
import shapely as sp
from route_crosscheck_station_treads import Surface,contact
from route_crosscheck_bus_map import Map
from route_crosscheck_station import root,load_glb_meshes,length
from swept_vehicle import read


def topology(s):
    road=np.isin(s.tags,["asphalt","junction_pad","gutter"])
    faces=s.tri[road]
    tags=s.tags[road]
    keys=np.rint(faces.reshape(-1,3)*1e4).astype(np.int64)
    _,indices,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    pts=faces.reshape(-1,3)[indices]
    map_tri=inv.reshape(-1,3)
    adj=defaultdict(list)
    for i,tri in enumerate(map_tri):
        for a,b in zip(tri,np.roll(tri,-1)):
            adj[tuple(sorted((int(a),int(b))))].append(i)
    locks=set()
    for k,v in adj.items():
        if len(v)!=2:locks.update(k)
    banks=s.tri[~road]
    nonroad=set(map(tuple,np.rint(banks.reshape(-1,3)*1e4).astype(np.int64)))
    for i,q in enumerate(np.rint(pts*1e4).astype(np.int64)):
        if tuple(q) in nonroad:locks.add(i)
    grad=s.grade[road]
    return road,pts,map_tri,adj,locks,grad,tags


def estimate(label):
    m=Map(3,label)
    s=Surface(m.folder)
    road,pts,tri,adj,locks,grad,tags=topology(s)
    layout=read(m.folder,"layout")
    corridors=[]
    for c in layout["trimmed_corridors"]:
        q=(np.array(c["centerline"])-m.origin[[0,2]])*[1,-1]
        line=sp.LineString(q)
        if c["level_id"]==0 and 1.<line.length<=9.:corridors.append(line)
    planar=defaultdict(list)
    for i,v in enumerate(pts):planar[tuple(np.round(v[:2],4))].append(i)
    candidates=[g for p,g in planar.items() if len(g)==2 and .012<abs(pts[g[0],2]-pts[g[1],2])<.08
                and any(line.distance(sp.Point(p))<4.5 for line in corridors)]
    pair,=candidates
    center=pts[pair[0],:2]
    region=length(pts[:,:2]-center)<5.5
    boundary={k for k,faces in adj.items() if len(faces)==1 and np.any(region[list(k)])}
    seams=[]
    for a,b in sorted(boundary):
        d=pts[b,:2]-pts[a,:2]
        if length(d)<.1:continue
        for c in {i for edge in boundary for i in edge}:
            if c==a or c==b:continue
            t=(pts[c,:2]-pts[a,:2])@d/(d@d)
            if not .001<t<.999 or length(pts[a,:2]+t*d-pts[c,:2])>.0002:continue
            if abs(pts[a,2]*(1-t)+t*pts[b,2]-pts[c,2])>.08:continue
            if not any(tuple(sorted((x,c))) in boundary for x in (a,b)):continue
            seams.append((a,b,c,t))
    linked=set(pair)
    constraints=[[(pair[0],1.),(pair[1],-1.)]]
    while True:
        selected=[s for s in seams if set(s[:3])&linked]
        if not selected:break
        for a,b,c,t in selected:
            linked.update((a,b,c))
            constraints.append([(a,1-t),(b,t),(c,-1.)])
            seams.remove((a,b,c,t))
    select=(set(np.flatnonzero(region))-locks)|linked
    active=np.array(sorted(select))
    loc={k:i for i,k in enumerate(active)}
    grad_map=np.zeros((len(tri),2,len(active)))
    for i,f in enumerate(tri):
        if not any(j in loc for j in f):continue
        coeff=np.linalg.inv(np.c_[pts[f,:2],np.ones(3)])[:2]
        for j,k in enumerate(f):
            if k in loc:grad_map[i,:,loc[k]]=coeff[:,j]
    C=np.zeros((len(constraints),len(active)))
    z=np.zeros(len(constraints))
    for i,row in enumerate(constraints):
        for v,w in row:
            C[i,loc[v]]=w
            z[i]-=w*pts[v,2]
    A=[];target=[]
    for k,ids in adj.items():
        if len(ids)!=2:continue
        i,j=ids
        if not any(v in loc for v in tri[[i,j]].ravel()):continue
        f=min(1.,length(pts[k[0],:2]-pts[k[1],:2]))
        w=.15 if 'gutter' in tags[ids] else 1.
        A.extend(f*w*(grad_map[i]-grad_map[j]))
        target.extend(-f*w*(grad[i]-grad[j]))
    A=np.asarray(A)
    H=A.T@A+np.eye(len(active))
    K=np.block([[H,C.T],[C,np.zeros((len(z),len(z)))]])
    shift=np.linalg.solve(K,np.r_[A.T@target,z])[:len(active)]
    values=pts[:,2].copy()
    values[active]+=shift
    s.tri[road,:,2]=values[tri]
    a,b,c=s.tri.transpose(1,0,2)
    normals=np.cross(b-a,c-a)
    s.grade=-normals[:,:2]/normals[:,2,None]
    s.z0=a[:,2]-(s.grade*a[:,:2]).sum(axis=1)
    s.trial=True
    gaps,names,point,travel=contact(label,"fit10",field=s,source_label="branch")
    max_grade=float(np.max(length(s.grade[road][np.any(np.isin(tri,active),axis=1)])))
    print("paired seam",center,"constraints",len(constraints),"active",len(active),
          "max shift",np.max(abs(shift)),"max grade",max_grade,"maximum tyre gap",np.max(gaps))
    assert np.max(gaps)<=.012 and np.max(abs(travel))<.075
    assert np.all(np.isin(names,["asphalt","junction_pad","gutter"]))
    out=root/f"logs/route-crosscheck-padgrade-{label}.json"
    out.write_text(json.dumps(dict(center=center.tolist(),constraints=len(constraints),vertices=pts[active].tolist(),
                    offsets_m=shift.tolist(),max_gap_m=float(np.max(gaps)),max_grade=max_grade),indent=2)+"\n")


if __name__=="__main__":estimate(sys.argv[1])

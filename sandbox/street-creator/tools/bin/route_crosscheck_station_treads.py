"""Resolve six individual tyre contacts on real exported triangles and the measured GLB."""
import json,sys,math
import numpy as np
import shapely as sp
from route_crosscheck_station import root, glb_parts, unit, length, load_glb_meshes, vehicle
from route_crosscheck_bus import normal


class Surface:
    def __init__(self,folder):
        samples=[]
        tags=[]
        for mesh in load_glb_meshes(folder/"street.glb").values():
            if mesh["tag"].startswith("marking"):continue
            tri=mesh["pos"][mesh["tris"]].astype(float)
            keep=np.all((tri[:,:,:2].max(axis=1)>[8.,-85.])&(tri[:,:,:2].min(axis=1)<[100.,12.]),axis=1)
            samples.extend(tri[keep])
            tags.extend([mesh["tag"]]*np.count_nonzero(keep))
        samples=np.array(samples)
        tri=sp.polygons(samples[:,:,:2])
        keep=sp.area(tri)>1.e-8
        self.tags=np.array(tags)[keep]
        self.tri=samples[keep]
        self.index=sp.STRtree(tri[keep])
        self.seams=[]
        a,b,c=self.tri.transpose(1,0,2)
        self.normal=np.cross(b-a,c-a)
        self.grade=-self.normal[:,:2]/self.normal[:,2,None]
        self.z0=a[:,2]-(self.grade*a[:,:2]).sum(axis=1)

    def sample(self,p):
        xy=p.reshape(-1,2)
        ix,tri=self.index.query(sp.points(xy),predicate="intersects")
        z=np.full(len(xy),-np.inf)
        val=self.z0[tri]+(self.grade[tri]*xy[ix]).sum(axis=1)
        np.maximum.at(z,ix,val)
        tags=np.full(len(xy),-1,dtype=int)
        same=z[ix]==val
        tags[ix[same]]=tri[same]
        if np.any(tags<0):
            missing=np.flatnonzero(tags<0)
            pairs,dist=self.index.query_nearest(sp.points(xy[missing]),return_distance=True,all_matches=False)
            if np.max(dist)>1.e-4:raise ValueError(f"uncovered coordinates: {xy[missing][:4]} separation {np.max(dist)}")
            self.seams.extend(dist.tolist())
            ix=missing[pairs[0]]
            tri=pairs[1]
            z[ix]=self.z0[tri]+(self.grade[tri]*xy[ix]).sum(axis=1)
            tags[ix]=tri
        return z.reshape(p.shape[:-1]),tags.reshape(p.shape[:-1])


def contact(label,key,probe=None,field=None,source_label=None):
    if field is None:field=Surface(root/'check'/label/'place_03')
    file=root/f'logs/route-crosscheck-station-{key}-{source_label or label}-03.json'
    data=json.loads(file.read_text())
    p=np.array(data["rear_axles"])
    heading=np.array(data["headings"])
    rear,parts=glb_parts()
    report=vehicle()[0]
    n=len(p)
    station=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
    spin=np.gradient(np.unwrap(np.arctan2(heading[:,1],heading[:,0])),station)
    if probe is not None:
        stations,offsets=probe
        indices=np.repeat(stations,len(offsets))
        shift=np.tile(offsets,len(stations))
        p=p[indices]+normal(heading[indices])*shift[:,None]
        heading=heading[indices]
        spin=spin[indices]
        n=len(indices)
    tread=[]
    for name,tri in parts:
        if not name.startswith("Tyre_"):continue
        pts=np.unique(tri.reshape(-1,3),axis=0)
        pts=pts[pts[:,1]<np.min(pts[:,1])+.06]
        tread.append((name,pts-rear))
    assert len(tread)==6
    ends=np.cumsum([0]+[len(a) for _,a in tread])
    world=np.broadcast_to(np.vstack([a for _,a in tread]),(n,ends[-1],3)).copy()
    axis=report["wheelbase"]
    for i,(name,pts) in enumerate(tread):
        if name not in ("Tyre_FL","Tyre_FR"):continue
        base=(pts[:,0].min()+pts[:,0].max())*.5
        yaw=np.arctan2(axis*spin,1.-base*spin)
        c,s=np.cos(yaw)[:,None],np.sin(yaw)[:,None]
        a,b=pts[:,0]-base,pts[:,2]-axis
        world[:,ends[i]:ends[i+1],0]=base+c*a+s*b
        world[:,ends[i]:ends[i+1],2]=axis-s*a+c*b
    rear_first=ends[2]
    roll=np.zeros(n)
    grade=np.zeros((n,2))
    floor=field.sample(p)[0]+rear[1]
    def contacts():
        mat=world.copy()
        c,s=np.cos(roll)[:,None],np.sin(roll)[:,None]
        a,b=world[:,rear_first:,0],world[:,rear_first:,1]
        mat[:,rear_first:,0]=c*a+s*b
        mat[:,rear_first:,1]=c*b-s*a
        up=unit(np.column_stack([-grade,np.ones(n)]))
        forward=unit(np.column_stack([heading,(heading*grade).sum(axis=1)]))
        direction=np.stack([np.cross(up,forward),up,forward],axis=1)
        pos=mat@direction+np.column_stack([p,floor])[:,None,:]
        z,tag=field.sample(pos[:,:,:2])
        offset=z-pos[:,:,2]
        indices=np.column_stack([np.argmax(offset[:,a:b],axis=1)+a for a,b in zip(ends,ends[1:])])
        idx=np.arange(n)[:,None]
        return offset[idx,indices],pos[idx,indices],tag[idx,indices]
    for _ in range(7):
        gaps,point,tags=contacts()
        fit=np.concatenate([point[:,:,:2]-p[:,None,:],np.ones((n,6,1))],axis=2)
        delta=np.linalg.solve(fit.transpose(0,2,1)@fit,(fit.transpose(0,2,1)@gaps[:,:,None]))[:,:,0]
        grade+=delta[:,:2]
        floor+=delta[:,2]
    for _ in range(4):
        gaps,point,tags=contacts()
        side=np.cross(unit(np.column_stack([-grade,np.ones(n)])),unit(np.column_stack([heading,(heading*grade).sum(axis=1)])))
        lateral=((point[:,2:]-np.column_stack([p,floor])[:,None,:])*side[:,None,:]).sum(axis=2)
        a=lateral-lateral.mean(axis=1,keepdims=True)
        diff=gaps[:,2:]-gaps[:,2:].mean(axis=1,keepdims=True)
        roll-=np.arctan((a*diff).sum(axis=1)/(a*a).sum(axis=1))
    gaps,point,tags=contacts()
    grounded=field.index.query(sp.points(point[:,:,:2].reshape(-1,2)),predicate="intersects")[0]
    assert np.unique(grounded).size==len(p)*6,"A final contact is unsupported"
    travel=gaps.copy()
    travel[:,2:]=np.max(gaps[:,2:],axis=1,keepdims=True)
    tread_gap=travel-gaps
    tag_names=field.tags[tags]
    if probe is not None:
        return tread_gap.max(axis=1).reshape(len(stations),len(offsets)),tag_names
    if hasattr(field,"trial"):
        return tread_gap,tag_names,point,travel
    print("contact",len(p),"stations",len(tread),"treads",np.unique(tag_names,return_counts=True),"seams",len(field.seams),max(field.seams,default=0.))
    for v,name in ((tread_gap,"gap"),(np.abs(travel),"travel")):
        idx=np.unravel_index(np.argmax(v),v.shape)
        print(name,"max",v[idx],"index",idx,"excess",np.count_nonzero(v>(.012 if name=="gap" else .075)))
    print("96",floor[96],grade[96],roll[96],travel[96],tread_gap[96])
    print("218",floor[218],grade[218],roll[218],travel[218],tread_gap[218])
    result=dict(label=label,source=file.name,seams_m=field.seams,refs=[t[0] for t in tread],grade_xy=grade.tolist(),rear_axle_z=floor.tolist(),
                rear_roll_deg=np.degrees(roll).tolist(),suspension_m=travel.tolist(),gaps_m=tread_gap.tolist(),
                ground_tags=tag_names.tolist(),ground_contacts=point.tolist(),steer_deg=np.degrees(np.arctan(spin*axis)).tolist())
    (root/f'logs/route-crosscheck-contacts-{key}-{label}-03.json').write_text(json.dumps(result,separators=(",",":"))+"\n")
    print("DONE")


if __name__=="__main__":contact(*sys.argv[1:])

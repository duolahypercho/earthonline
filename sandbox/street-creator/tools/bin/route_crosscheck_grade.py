"""Stationary wheel contact on the drawn road. No speed, acceleration, tire
compression or suspension model. Grade is positive uphill and crossfall
is positive when the driver's left contact is higher. Angles are degrees.
"""
import argparse,json,math
import numpy as np
import shapely as sp
from swept_vehicle import root,read,load_glb_meshes,DRIVE
from route_crosscheck_replay import spec,sha

RUNNING={"Travel","TurnOnly","SharedYield","SharedStreet","Alley","BusOnly","Ramp","AccelerationLane"}
COLUMNS=("east_m","north_m","station_m","grade_left_pct","grade_right_pct","pitch_deg","roll_front_deg",
         "roll_rear_deg","crossfall_front_pct","crossfall_rear_pct","twist_deg","diagonal_mm","wheel_fit_rms_mm")
METRICS=("grade_left_pct","grade_right_pct","pitch_deg","roll_front_deg","roll_rear_deg","twist_deg","diagonal_mm")


def contacts(folder,xy,expected):
    # No smoothing, terrain fallback, or closing seams. Exact XY triangle
    # membership; choose the closest deck to the lane's recorded height.
    triangles=[]
    tags=[]
    indices=[]
    for stem in ("street","horizon"):
        for m in load_glb_meshes(folder/(stem+".glb")).values():
            tag=m["tag"].removeprefix("halo_")
            if tag not in DRIVE: continue
            q=m["pos"][m["tris"]].astype(float)
            triangles.append(q)
            tags.extend([stem+":"+tag]*len(q))
            indices.extend(range(len(q)))
    q=np.concatenate(triangles)
    faces=sp.polygons(q[:,:,:2])
    ok=sp.area(faces)>0.
    q=q[ok]
    ids=np.asarray(indices)[ok]
    names=np.asarray(tags)[ok]
    grid=sp.STRtree(faces[ok])
    points=xy.reshape(-1,2)
    i,j=grid.query(sp.points(points),predicate="intersects")
    a,b,c=q[j].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    z=a[:,2]-np.sum((points[i]-a[:,:2])*n[:,:2],axis=1)/n[:,2]
    order=np.lexsort((j,np.abs(z-expected.ravel()[i]),i))
    row=order[np.r_[True,np.diff(i[order])!=0]]
    height=np.full(len(points),np.nan)
    chosen=np.full(len(points),-1,dtype=int)
    height[i[row]]=z[row]
    chosen[i[row]]=j[row]
    span=np.zeros(len(points))
    np.maximum.at(span,i,np.abs(z-height[i]))
    return height.reshape(-1,4),chosen.reshape(-1,4),names,ids,span.reshape(-1,4)


def lanes(folder,profile,step):
    net={v["id"]:v for v in read(folder,"network")["corridors"]}
    ways={v["id"]:v for v in read(folder,"source")["ways"]}
    sections={v["corridor_id"]:v for v in read(folder,"sections")}
    meta=read(folder,"metadata")
    origin=np.array(meta["origin_game_xyz"])
    radius=meta["radius_m"]
    _,front,rear,tf,tr=profile["wheels"]
    positions=[]
    predicted=[]
    groups=[]
    for lane in read(folder,"contract")["traffic_graph"]["lanes"]:
        if lane["level_id"]!=0 or lane["kind"] not in RUNNING:continue
        points=(np.asarray(lane["centerline_3d"])-origin)[:,[0,2,1]]*[1,-1,1]
        if sp.LineString(points[:,:2]).distance(sp.Point(0.,0.))>radius:continue
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1))]
        L=lengths[-1]
        if L<=0.:continue
        stations=np.unique(np.r_[np.arange(0.,L,step),L])
        def at(s):return np.stack([np.interp(s,lengths,v) for v in points.T],axis=-1)
        center=at(stations)
        keep=np.linalg.norm(center[:,:2],axis=1)<=radius
        stations=stations[keep]
        center=center[keep]
        if not len(stations):continue
        delta=at(stations+front)-at(stations+rear)
        heading=delta[:,:2]/np.linalg.norm(delta[:,:2],axis=1)[:,None]
        left=np.stack([-heading[:,1],heading[:,0]],axis=1)
        spec=np.array([[front,tf/2],[front,-tf/2],[rear,tr/2],[rear,-tr/2]])
        xy=center[:,None,:2]+spec[:,0,None]*heading[:,None,:]+spec[:,1,None]*left[:,None,:]
        positions.append(xy)
        predicted.append(center[:,2,None]+spec[:,0]*delta[:,2,None]/np.linalg.norm(delta[:,:2],axis=1)[:,None])
        cid=lane["corridor_id"]
        corridor=net[cid]
        section=sections[cid]
        src=ways[lane["way_id"]]
        groups.append(dict(lane=lane["id"],way=lane["way_id"],name=src["name"] or corridor["name"] or "(unnamed)",
             road_class=src["highway"],kind=lane["kind"],direction=lane["direction"],corridor=cid,
             width_m=lane["width_m"],carriageway_m=section["carriage_left_m"]+section["carriage_right_m"],
             center=center[:,:2],stations=stations,interior=(stations+rear>=0.)&(stations+front<=L)))
    return groups,np.concatenate(positions),np.concatenate(predicted)


def audit(label,site,step,check_survey=False):
    folder=root/"check"/label/f"place_{site:02}"
    profile=spec()["CatalogueSedan"]
    groups,xy,predicted=lanes(folder,profile,step)
    z,face,tag,index,span=contacts(folder,xy,predicted)
    _,front,rear,tf,tr=profile["wheels"]
    fl,fr,rl,rr=z.T
    gl=(fl-rl)/(front-rear)
    gr=(fr-rr)/(front-rear)
    sf=(fl-fr)/tf
    sr=(rl-rr)/tr
    angle=lambda x:np.degrees(np.arctan(x))
    diagonal=1000.*((fl-fr)-(rl-rr))
    # The least-squares suspension mismatch compensates the unequal tracks.
    residual=1000.*np.abs(sf-sr)*tf*tr/(2.*math.hypot(tf,tr)*math.sqrt(2.))
    result=np.stack([100.*gl,100.*gr,angle((gl+gr)/2.),angle(sf),angle(sr),
                  100.*sf,100.*sr,angle(sf)-angle(sr),diagonal,residual],axis=1)
    records=[]
    start=0
    for group in groups:
        stations=group.pop("stations")
        center=group.pop("center")
        interior=group.pop("interior")
        rows=np.c_[center,stations,result[start:start+len(stations)]]
        samples=[]
        for i,row in enumerate(rows,start):
            local=i-start
            if not np.isfinite(row).all():
                samples.append(dict(row=row[:3].tolist(),missing=np.flatnonzero(face[i]<0).tolist(),interior=bool(interior[local])))
                continue
            samples.append(dict(row=row.tolist(),interior=bool(interior[local]),wheel_z_m=z[i].tolist(),
                faces=[[tag[j],int(index[j])]for j in face[i]],stack_spread_m=float(span[i].max())))
        records.append(dict(**group,samples=samples))
        start+=len(stations)
    out=dict(label=label,site=site,scope="At grade, 120m, stationary profile",step_m=step,profile=profile,
        assumptions="Wheel heights are sampled at the axle contact centers. Positive crossfall means the driver's left side is higher. Roll is the angle of each wheel axle in the vertical section, without speed, inertia, steering load, suspension travel or tire deflection.",
        wheels=["FL","FR","RL","RR"],columns=COLUMNS,records=records,
        inputs={f:sha(folder/f)for f in ("street.glb","horizon.glb","contract.json","network.json","sections.json","source.json")})
    if check_survey:
        from road_dem import profiles
        origin=np.array(read(folder,"metadata")["origin_game_xyz"])
        measurements=[s for r in records for s in r["samples"] if s["interior"] and "missing" not in s]
        centers=np.asarray([s["row"][:2] for s in measurements])
        ground,trace=profiles(folder.name,centers*[1,-1]+origin[[0,2]])
        baseline=root/"check/wing7"/folder.name
        grid=read(baseline,"elevation")
        middle=grid["dim"]//2
        native_origin=read(baseline,"metadata")["origin_game_xyz"]
        assert np.allclose([grid["x0"]+middle*grid["step_m"],grid["z0"]+middle*grid["step_m"]],
                           np.asarray(native_origin)[[0,2]],atol=1e-7,rtol=0.)
        lift=native_origin[1]-grid["y"][middle*grid["dim"]+middle]
        out["survey"]=dict(source=trace,navd88_to_game_m=-1.519,road_lift_m=lift,
            lift_source="wing7 origin.y minus the central cell of its uncorrected elevation grid",
            note="Wheel-height mean relative to the 1 m ground sample at the sedan center. The lift-adjusted departure retains the local crown and grade. Use as a screening departure, not a surveyed surface acceptance test.")
        for item,y in zip(measurements,ground):
            if np.isfinite(y):
                item["survey_y_m"]=float(y-1.519)
                item["departure_m"]=float(np.mean(item["wheel_z_m"])+origin[1]-item["survey_y_m"])
                item["departure_without_lift_m"]=item["departure_m"]-lift
    path=root/f"logs/route-crosscheck-grade-{label}-{site:02}.json"
    path.write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
    return out


def summary(data):
    rows=[(r,s)for r in data["records"]for s in r["samples"]]
    valid=[(r,s)for r,s in rows if "missing" not in s and s["interior"]]
    interior=sum(s["interior"] for r,s in rows)
    print(f'{data["label"]} {data["site"]:02} {len(data["records"])} lanes, {len(valid)}/{interior} supported interior stations, '
          f'{sum("missing" in s for _,s in rows)} incomplete ({sum("missing" in s and s["interior"] for _,s in rows)} interior)')
    if not valid:return
    for key in METRICS:
        i=COLUMNS.index(key)
        v=np.array([s["row"][i] for _,s in valid])
        j=int(np.argmax(abs(v)))
        lane,sample=valid[j]
        x,y,station=sample["row"][:3]
        print(f'  {key:18} p95 {np.percentile(abs(v),95):6.2f}  peak {v[j]:7.2f}  {lane["name"]} #{lane["way"]} '
              f'({x:.2f},{y:.2f}) s={station:.2f}')
    departures=[(r,s)for r,s in valid if "departure_m" in s]
    if departures:
        values=np.array([s["departure_m"] for _,s in departures])
        adjusted=np.array([s["departure_without_lift_m"] for _,s in departures])
        print(f'  USGS absolute departure median/p95 {np.median(abs(values)):.2f}/{np.percentile(abs(values),95):.2f} m, '
              f'without lift {np.median(abs(adjusted)):.2f}/{np.percentile(abs(adjusted),95):.2f} m')
        seen=set()
        for idx in np.argsort(-abs(adjusted)):
            road,m=departures[idx]
            if road["way"] in seen or abs(adjusted[idx])<1.:continue
            seen.add(road["way"])
            print(f'  check departure {values[idx]:+.2f} m raw / {adjusted[idx]:+.2f} m adjusted '
                  f'{road["name"]} #{road["way"]} at ({m["row"][0]:.2f},{m["row"][1]:.2f})')
    for word in ("Magellan","Marcela"):
        subset=[s["row"]for r,s in valid if word in r["name"]]
        if not subset:continue
        values=np.asarray(subset)
        peak=lambda k:float(np.max(np.abs(values[:,COLUMNS.index(k)])))
        print(f'  {word}: {len(values)} samples, grade {max(peak("grade_left_pct"),peak("grade_right_pct")):.2f}%, '
              f'roll {max(peak("roll_front_deg"),peak("roll_rear_deg")):.2f}°, twist {peak("twist_deg"):.2f}°')


def compare(data,base):
    assert data["profile"]==base["profile"] and data["step_m"]==base["step_m"]
    def points(x):
        return {(r["lane"],round(s["row"][2],5)):(r,s)for r in x["records"]for s in r["samples"]
               if s["interior"] and "missing" not in s}
    old,new=points(base),points(data)
    keys=[key for key in old.keys()&new.keys()
          if np.linalg.norm(np.subtract(old[key][1]["row"][:2],new[key][1]["row"][:2]))<1.e-5]
    print(f'  comparison to {base["label"]}: {len(keys)} matched stations ({len(old)-len(keys)} old / {len(new)-len(keys)} new unmatched)')
    if not keys:return
    for key in METRICS:
        i=COLUMNS.index(key)
        a=np.asarray([old[k][1]["row"][i]for k in keys])
        b=np.asarray([new[k][1]["row"][i]for k in keys])
        j=int(np.argmax(abs(b-a)))
        lane,sample=new[keys[j]]
        print(f'    {key:18} max |value| {max(abs(a)):.3f} -> {max(abs(b)):.3f}, '
              f'largest change {b[j]-a[j]:+.3f} at {lane["name"]} ({sample["row"][0]:.2f},{sample["row"][1]:.2f})')


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("sites",type=int,nargs="*",default=list(range(1,7)))
    cli.add_argument("--step",type=float,default=.5)
    cli.add_argument("--compare")
    cli.add_argument("--survey",action="store_true",help="compare to 1 m USGS heights in the same site frame")
    args=cli.parse_args()
    if not math.isfinite(args.step) or args.step<=0.:cli.error("Step must be positive")
    for site in args.sites:
        path=root/"check"/args.label/f"place_{site:02}"
        if not all((path/f).is_file() for f in ("street.glb","horizon.glb","metadata.json","contract.json",
                                                  "network.json","sections.json","source.json")):
            cli.error(f"Export is incomplete at {path}")
        data=audit(args.label,site,args.step,args.survey)
        summary(data)
        if args.compare:
            path=root/f"logs/route-crosscheck-grade-{args.compare}-{site:02}.json"
            compare(data,json.loads(path.read_bytes()) if path.exists() else audit(args.compare,site,args.step))

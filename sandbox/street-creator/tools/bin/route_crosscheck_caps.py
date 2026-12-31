"""Audit unkerbed trail edge treatment using actual rendered contact strips."""
import json,sys
import numpy as np
import shapely as sp
from route_crosscheck_paths import root,read,normal,unit,sha
from swept_vehicle import load_glb_meshes

WALK={"sidewalk","bike_lane","plaza","curb_ramp","driveway_apron"}
CAP={"curb_top","curb_top_red"}
PAVE={"asphalt","gutter","junction_pad","bus_lane","median","rail"}


def triangles(folder):
    tags=[]
    ids=[]
    faces=[]
    for glb in ("street","horizon","terrain_skirt"):
        for mesh in load_glb_meshes(folder/(glb+".glb")).values():
            name=mesh["tag"].removeprefix("halo_")
            if name not in WALK|CAP|PAVE|{"terrain_skirt","curb_face","curb_face_red","verge","grass"}:continue
            tri=mesh["pos"][mesh["tris"]].astype(float)
            faces.append(tri)
            tags.extend([name]*len(tri))
            ids.extend(range(len(tri)))
    xyz=np.concatenate(faces)
    poly=sp.polygons(xyz[:,:,:2])
    return np.asarray(tags),np.asarray(ids),xyz,poly


def audit(label,site):
    name=f"place_{site:02}"
    folder=root/"check"/label/name
    origin=np.asarray(read(folder,"metadata")["origin_game_xyz"])
    net=read(folder,"network")["corridors"]
    layout=read(folder,"layout")["trimmed_corridors"]
    sections=read(folder,"sections")
    tags,ids,xyz,poly=triangles(folder)
    idx=sp.STRtree(poly)
    curb=sp.STRtree(poly[np.isin(tags,list(CAP))])
    drive=sp.STRtree(poly[np.isin(tags,list(PAVE))])
    face=sp.STRtree(poly[np.isin(tags,["curb_face","curb_face_red"])])
    records=[]
    affected=[]
    for i,c in enumerate(net):
        if c["highway"] not in ("path","footway","cycleway","pedestrian","track") or c["level_id"]!=0 or c["stairway"] or sections[i]["has_kerb"]:continue
        t=layout[i]
        if len(t["centerline"])<2:continue
        line=sp.LineString((np.asarray(t["centerline"])-origin[[0,2]])*[1,-1])
        station=np.arange(.25,line.length,.5)
        xy=sp.get_coordinates(sp.line_interpolate_point(line,station))
        keep=np.linalg.norm(xy,axis=1)<=120.
        xy,station=xy[keep],station[keep]
        if not len(xy):continue
        at=lambda d:sp.get_coordinates(sp.line_interpolate_point(line,np.clip(station+d,0,line.length)))
        normals=normal(unit(at(.04)-at(-.04)))
        endpoints=sp.points(xy)
        d=drive.query_nearest(endpoints,return_distance=True,all_matches=False)[1]
        width=np.array([sections[i]["carriage_right_m"]*t["right_scale"],sections[i]["carriage_left_m"]*t["left_scale"]])
        rows=[]
        for side,sgn in enumerate([-1,1]):
            starts=xy+sgn*normals*(width[side]-.035)
            ends=xy+sgn*normals*(width[side]+.32)
            probes=sp.linestrings(np.stack([starts,ends],axis=1))
            for k in np.unique(curb.query(probes,predicate="intersects")[0]):
                p=xy[k]
                q=probes[k]
                if d[k]<2.5 or min(station[k],line.length-station[k])<3.0:continue
                hits=idx.query(q,predicate="intersects")
                edges=[]
                for j in hits:
                    cut=sp.intersection(poly[j],q)
                    if cut.length<=0:continue
                    v=sgn*(sp.get_coordinates(cut)-p)@normals[k]
                    edges.append([tags[j],int(ids[j]),float(v.min()),float(v.max())])
                kerbs=[e for e in edges if e[0] in CAP]
                if not kerbs:continue
                a=min(e[2] for e in kerbs)
                b=max(e[3] for e in kerbs)
                if abs(a-width[side])>.025 or not .10<=b-a<=.20:continue
                kcenter=sp.Point(p+sgn*normals[k]*(a+b)*.5)
                face_hit=len(face.query(kcenter.buffer(.2),predicate="intersects"))>0
                covering=idx.query(kcenter,predicate="intersects")
                below=[tags[j] for j in covering if tags[j]not in CAP]
                row=dict(station_m=station[k],side=sgn,xy_m=p.tolist(),cap_span_m=[a,b],
                         nearest_road_m=d[k],face_nearby=face_hit,other_cover=below,
                         contacts=sorted(edges,key=lambda e:e[2]))
                rows.append(row)
                affected.append(row)
        if rows:
            print(site,i,c["source_way_ids"],c["surface"],"stations",len(rows),"span m",len(rows)*.5,
                  "face near",sum(r["face_nearby"] for r in rows),"extra support",sum(bool(r["other_cover"]) for r in rows),
                  "other cover",sorted({k for r in rows for k in r["other_cover"]}))
        records.append(dict(index=i,ways=c["source_way_ids"],surface=c["surface"],rows=rows))
    out=dict(label=label,site=site,proof="cap edge on detached unkerbed corridor, >2.5 m from drive surfaces and >3 m from corridor ends",
             source_sha={x:sha(folder/x)for x in ("street.glb","terrain_skirt.glb","horizon.glb","sections.json","layout.json","network.json")},paths=records)
    target=root/f"logs/route-crosscheck-caps-{label}-{site:02}.json"
    target.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")
    print("DONE",name,len(affected),"potential cap sections",sha(target))


if __name__=="__main__":
    for s in sys.argv[2:]:audit(sys.argv[1],int(s))

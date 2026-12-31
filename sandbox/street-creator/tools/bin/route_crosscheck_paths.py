"""Compare detached paths with the surveyed grade and the actual GLB faces.

At each trimmed path station, sample the other two contacts at 79% of
the nominal half-width. No nearest-face fallback or inferred sidewalk
surface is used. The source class and rendered material are separate:
an OSM footway with no surface tag is not evidence of a dirt trail.
"""
import argparse,json
import numpy as np
import shapely as sp
from swept_vehicle import root,read,load_glb_meshes,DRIVE,normal,unit
from route_crosscheck_replay import sha
from road_dem import profiles

DETACHED={"path","pedestrian","footway","cycleway","track","bridleway"}
PAVING={"sidewalk","bike_lane","plaza","curb_ramp","driveway_apron"}
UNPAVED={"dirt","earth","ground","compacted","gravel","fine_gravel","grass","sand","mud"}


class Mesh:
    def __init__(self,folder):
        surfaces=read(folder,"trail_surfaces")
        groups=[]
        ids=[]
        tags=[]
        materials=[]
        for stem in ("street","horizon"):
            for mesh in load_glb_meshes(folder/(stem+".glb")).values():
                tag=mesh["tag"].removeprefix("halo_")
                if tag not in PAVING|DRIVE:continue
                face=mesh["pos"][mesh["tris"]].astype(float)
                mat=np.full(len(face),"",dtype="U24")
                for key,indices in surfaces.get(("street_" if stem=="street" else "halo_")+tag,{}).items():
                    mat[np.asarray(indices,dtype=int)]=key
                groups.append(face)
                ids.extend(range(len(face)))
                tags.extend([stem+":"+tag]*len(face))
                materials.extend(mat.tolist())
        tri=np.concatenate(groups)
        poly=sp.polygons(tri[:,:,:2])
        ok=sp.area(poly)>0.
        self.faces=tri[ok]
        self.polys=poly[ok]
        self.ids=np.asarray(ids)[ok]
        self.tags=np.asarray(tags)[ok]
        self.material=np.asarray(materials)[ok]
        self.road=np.asarray([s.split(":")[1] in DRIVE for s in self.tags])
        self.index=sp.STRtree(self.polys)
        self.road_index=sp.STRtree(self.polys[self.road])

    def sample(self,xyz):
        xy=xyz.reshape(-1,2)
        pts=sp.points(xy)
        i,j=self.index.query(pts,predicate="intersects")
        a,b,c=self.faces[j].transpose(1,0,2)
        n=np.cross(b-a,c-a)
        z=a[:,2]-np.sum((xy[i]-a[:,:2])*n[:,:2],axis=1)/n[:,2]
        # Pick the trail face in a shared mouth, and keep the road hit
        # as separate evidence of an overlap or a legitimate crossing.
        order=np.lexsort((j,-z,self.road[j],i))
        first=order[np.r_[True,np.diff(i[order])!=0]] if len(order) else order
        height=np.full(len(xy),np.nan)
        height[i[first]]=z[first]
        index=np.full(len(xy),-1,int)
        index[i[first]]=j[first]
        road_hits=np.zeros(len(xy),bool)
        road_hits[i[self.road[j]]]=True
        out=self.road_index.query_nearest(pts,return_distance=True,all_matches=False)
        road_distance=np.full(len(pts),np.nan)
        road_distance[out[0][0]]=out[1]
        return [v.reshape(-1,3)for v in (height,index,road_hits,road_distance)]


def sample(folder,meta,source,network,layout,sections,refs,mesh,candidate):
    origin=np.asarray(meta["origin_game_xyz"])
    c=network[candidate]
    t=layout["trimmed_corridors"][candidate]
    sec=sections[candidate]
    assert c["id"]==sec["corridor_id"]==t["corridor_id"]
    center=np.asarray(t["centerline"])
    if len(center)<2:return None
    line=sp.LineString((center-origin[[0,2]])*[1,-1])
    if not line.length or line.distance(sp.Point(0,0))>meta["halo_m"]:return None
    stations=np.arange(.25,line.length,.5)
    if not len(stations):stations=np.array([line.length*.5])
    at=lambda s:sp.get_coordinates(sp.line_interpolate_point(line,np.clip(s,0.,line.length)))
    pts=at(stations)
    keep=np.linalg.norm(pts,axis=1)<=meta["halo_m"]
    pts,stations=pts[keep],stations[keep]
    if not len(stations):return None
    heading=unit(at(stations+.04)-at(stations-.04))
    side=normal(heading)
    left=sec["carriage_left_m"]*t["left_scale"]
    right=sec["carriage_right_m"]*t["right_scale"]
    if min(left,right)<=0.:return None
    xy=np.stack([pts+.79*left*side,pts,pts-.79*right*side],axis=1)
    z,face,road,road_delta=mesh.sample(xy)
    survey,info=profiles(folder.name,xy.reshape(-1,2)*[1,-1]+origin[[0,2]])
    survey=survey.reshape(-1,3)-1.519
    width=.79*(left+right)
    mesh_cross=100.*(z[:,0]-z[:,2])/width
    survey_cross=100.*(survey[:,0]-survey[:,2])/width
    grade=np.full(len(pts),np.nan)
    survey_grade=grade.copy()
    if len(pts)>4:
        dist=stations[4:]-stations[:-4]
        grade[2:-2]=100.*(z[4:,1]-z[:-4,1])/dist
        survey_grade[2:-2]=100.*(survey[4:,1]-survey[:-4,1])/dist
    ways=[str(w) for w in c["source_way_ids"]]
    original=[sp.LineString(refs[k]["xy"]) for k in ways
              if k in refs and len(refs[k].get("xy",[]))>1 and None not in refs[k]["xy"]]
    raw_dist=sp.distance(sp.points(pts),sp.union_all(original)) if original else np.full(len(pts),np.nan)
    records=[]
    for i,s in enumerate(stations):
        idx=face[i]
        kinds=[mesh.tags[k] if k>=0 else None for k in idx]
        observed=all(k and k.split(":")[1]in ("sidewalk","bike_lane","plaza") for k in kinds)
        raw=[float(v)if np.isfinite(v)else None for v in z[i]+origin[1]]
        ground=[float(v)if np.isfinite(v)else None for v in survey[i]]
        q=dict(station_m=float(s),xy_m=pts[i].tolist(),in_core=bool(np.linalg.norm(pts[i])<=meta["radius_m"]),
               surface_triplet=observed,heights_m=raw,survey_m=ground,
               contacts=[[kinds[n],int(mesh.ids[k]),mesh.material[k]] if k>=0 else None for n,k in enumerate(idx)],
               road_contacts=road[i].tolist(),nearest_drive_m=float(np.min(road_delta[i])),
               end_distance_m=float(min(s,line.length-s)))
        if np.isfinite(raw_dist[i]):q["mapped_axis_offset_m"]=float(raw_dist[i])
        if observed:q["crossfall_pct"]=float(mesh_cross[i])
        if np.isfinite(survey_cross[i]):q["survey_crossfall_pct"]=float(survey_cross[i])
        if np.isfinite(grade[i]):q["running_pct"]=float(grade[i])
        if np.isfinite(survey_grade[i]):q["survey_running_pct"]=float(survey_grade[i])
        records.append(q)
    tags={k:refs.get(k,{}).get("tags",{})for k in ways}
    source_info={k:{n:source[k].get(n) for n in ("name","highway","surface","width_m","provenance")}
                 for k in ways if k in source}
    return dict(index=candidate,corridor_id=c["id"],kind=c["highway"],name=c["name"],
          ways=ways,surface=c["surface"],source=source_info,tags=tags,width_m=left+right,
          longitudinal_m=float(line.length),start_trim_m=t["trim_start_m"],end_trim_m=t["trim_end_m"],
          seam_clipped=t["seam_clipped"],probe_spacing_m=width,
          reported_unpaved=c["surface"] in UNPAVED,source_node_counts={k:len(refs.get(k,{}).get("refs",[]))for k in ways},
          rendered_nodes=len(center),samples=records),info


def summary(path):
    rows=path["samples"]
    core=[r for r in rows if r["in_core"]]
    direct=[r for r in core if r["surface_triplet"]]
    if not direct:return
    magnitudes=[abs(r["crossfall_pct"])for r in direct]
    peak=max(direct,key=lambda v:abs(v["crossfall_pct"]))
    survey=[abs(r["survey_crossfall_pct"])for r in direct if "survey_crossfall_pct"in r]
    nearest=min(r["nearest_drive_m"]for r in core)
    mapped=max((r.get("mapped_axis_offset_m",0.)for r in core),default=0.)
    conflicts=sum(any(r["road_contacts"])for r in core)
    grade=[abs(r["running_pct"])for r in direct if "running_pct"in r]
    idx=path["index"]
    print(f'  {idx} {path["name"] or "(unnamed)"} #{"/".join(path["ways"])} {path["kind"]} '
          f'{len(direct)}/{len(core)}  peak {peak["crossfall_pct"]:+.1f}% '
          f'at ({peak["xy_m"][0]:.2f},{peak["xy_m"][1]:.2f}) '
          f'survey {peak.get("survey_crossfall_pct",float("nan")):+.1f}% '
          f'p95 {np.percentile(magnitudes,95):.1f}% vs survey {np.percentile(survey,95) if survey else float("nan"):.1f}% '
          f'max run {max(grade,default=0):.1f}% closest road {nearest:.2f}m, {conflicts} shared stations, '
          f'max source offset {mapped:.2f}m')


def audit(label,site,focus):
    folder=root/"check"/label/f"place_{site:02}"
    rawfile=root/f"logs/reference_nodes_{site:02}.json"
    raw=json.loads(rawfile.read_bytes())
    pin=next(q for q in json.loads((root/"records/sources.json").read_bytes())if q["source"]=="osm/SanFrancisco.osm.gz")
    assert pin["sha256"]==raw["sha256"]
    refs={q["id"]:q for q in raw["ways"]}
    meta=read(folder,"metadata")
    network=read(folder,"network")["corridors"]
    layout=read(folder,"layout")
    sections=read(folder,"sections")
    source={q["id"]:q for q in read(folder,"source")["ways"]}
    mesh=Mesh(folder)
    paths=[]
    survey=None
    for k,c in enumerate(network):
        if c["highway"]not in DETACHED or c["level_id"]!=0 or c["stairway"]:continue
        result=sample(folder,meta,source,network,layout,sections,refs,mesh,k)
        if result is None:continue
        path,survey=result
        paths.append(path)
    out=dict(site=site,label=label,source=pin,reference_nodes_sha256=sha(rawfile),survey=survey,navd88_to_game_m=-1.519,
        radius_m=meta["radius_m"],halo_m=meta["halo_m"],probe_fraction=.79,step_m=.5,
        inputs={name:sha(folder/name)for name in ("street.glb","horizon.glb","network.json","layout.json","sections.json","source.json","trail_surfaces.json")},
        paths=paths)
    path=root/f"logs/route-crosscheck-paths-{label}-{site:02}.json"
    path.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")
    core=[q for p in paths for q in p["samples"]if q["in_core"]]
    valid=[q for q in core if q["surface_triplet"]]
    print(f'{site:02} {len(paths)} paths in halo, {len(valid)}/{len(core)} core triplets supported; '
          f'{sum(any(q["road_contacts"]) for q in core)} contact road, '
          f'{sum(abs(q["crossfall_pct"])>8. for q in valid)} above 8% crossfall')
    for p in paths:
        if p["index"]in focus or (not focus and any(q["in_core"]and abs(q.get("crossfall_pct",0))>10 for q in p["samples"])):
            summary(p)
    print("DONE",sha(path))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("sites",nargs="*",type=int,default=list(range(1,7)))
    cli.add_argument("--focus",nargs="+",type=int,default=[])
    args=cli.parse_args()
    for site in args.sites:audit(args.label,site,args.focus)

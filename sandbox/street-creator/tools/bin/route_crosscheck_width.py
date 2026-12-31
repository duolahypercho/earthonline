"""Measure contiguous width at detached trail stations on the actual walk faces."""
import argparse,json
import numpy as np
import shapely as sp
from route_crosscheck_paths import Mesh,root,read,sha,normal,unit


def section_width(mesh,probe,point,n):
    ids=mesh.index.query(probe,predicate="intersects")
    ids=ids[~mesh.road[ids]]
    intervals=[]
    if len(ids):
        intersections=sp.intersection(mesh.polys[ids],probe)
        for part in sp.get_parts(intersections):
            if part.geom_type!="LineString":continue
            xy=(sp.get_coordinates(part)-point)@n
            intervals.append((xy.min(),xy.max()))
    # Neighboring triangles share exact world positions. Resolve arithmetic
    # roundoff when the section line passes through one welded vertex.
    groups=[]
    for a,b in sorted(intervals):
        if groups and a<=groups[-1][1]+1e-8:
            groups[-1][1]=max(b,groups[-1][1])
        else:groups.append([a,b])
    for a,b in groups:
        if a<=0<=b:return -a,b,groups
    return 0.,0.,groups


def audit(label,site):
    base=root/"check"/label/f"place_{site:02}"
    proof=root/f"logs/route-crosscheck-paths-{label}-{site:02}.json"
    report=json.loads(proof.read_bytes())
    for name,val in report["inputs"].items():assert sha(base/name)==val
    mesh=Mesh(base)
    layout=read(base,"layout")["trimmed_corridors"]
    origin=np.asarray(read(base,"metadata")["origin_game_xyz"])
    rows=[]
    for path in report["paths"]:
        index=path["index"]
        trim=layout[index]
        line=sp.LineString((np.asarray(trim["centerline"])-origin[[0,2]])*[1,-1])
        core=[s for s in path["samples"]if s["in_core"]]
        if not core:continue
        probes=np.asarray([s["xy_m"] for s in core])
        stations=np.asarray([s["station_m"]for s in core])
        at=lambda s:sp.get_coordinates(sp.line_interpolate_point(line,np.clip(s,0.,line.length)))
        sides=normal(unit(at(stations+.04)-at(stations-.04)))
        width=path["width_m"]
        cuts=sp.linestrings(np.stack([probes-width*sides,probes+width*sides],axis=1))
        samples=[]
        for row,probe,pt,n in zip(core,cuts,probes,sides):
            a,b,bands=section_width(mesh,probe,pt,n)
            samples.append(dict(station_m=row["station_m"],xy_m=pt.tolist(),left_m=a,right_m=b,width_m=a+b,
                nominal_width_m=width,road_mouth=any(row["road_contacts"]),crossfall_pct=row.get("crossfall_pct"),
                occupied_bands_m=bands,
                running_pct=row.get("running_pct"),survey_running_pct=row.get("survey_running_pct"),
                survey_crossfall_pct=row.get("survey_crossfall_pct"),actual_contacts=row["contacts"]))
        rows.append(dict(index=index,way_ids=path["ways"],name=path["name"],width_m=width,samples=samples))
    kept=[s for row in rows for s in row["samples"]if not s["road_mouth"]]
    dest=root/f"logs/route-crosscheck-width-{label}-{site:02}.json"
    vertices=mesh.faces[~mesh.road].reshape(-1,3)
    xy,idx=np.unique(vertices[:,:2],axis=0,return_inverse=True)
    lowest=np.full(len(xy),np.inf)
    highest=np.full(len(xy),-np.inf)
    np.maximum.at(highest,idx.ravel(),vertices[:,2])
    np.minimum.at(lowest,idx.ravel(),vertices[:,2])
    jumps=[]
    for k in np.where(highest-lowest>.001)[0]:
        point=sp.Point(xy[k])
        touched=[]
        for row in rows:
            center=[s["xy_m"] for s in row["samples"]]
            if len(center)>1 and sp.LineString(center).distance(point)<=row["width_m"]*.5:
                touched.append(row["index"])
        if touched:
            jumps.append(dict(xy_m=xy[k].tolist(),height_interval_m=[lowest[k],highest[k]],
                              jump_m=highest[k]-lowest[k],path_indices=touched))
    out=dict(label=label,site=site,source_proof_sha256=sha(proof),paths=rows,coincident_vertex_jumps=jumps)
    if jumps:print("Coincident XY height mismatches",jumps)
    dest.write_text(json.dumps(out,allow_nan=False,separators=(",",":"))+"\n")
    print(label,site,len(kept),"independent widths","min",round(min(s["width_m"]for s in kept),3),
          "narrow",sum(s["width_m"]<1.219 for s in kept),"below 97% nominal",sum(s["width_m"]<.97*s["nominal_width_m"]for s in kept))
    for row in rows:
        valid=[s for s in row["samples"]if not s["road_mouth"]]
        if not valid:continue
        worst=min(valid,key=lambda s:s["width_m"])
        peak=max(valid,key=lambda s:abs(s["running_pct"]or 0))
        if worst["width_m"]<.97*row["width_m"] or abs(peak["running_pct"]or 0)>12:
            print(row["index"],row["way_ids"],"min",round(worst["width_m"],3),"nominal",round(row["width_m"],3),
                np.round(worst["xy_m"],2),"max run",round(peak["running_pct"]or 0,2),np.round(peak["xy_m"],2),"survey",round(peak["survey_running_pct"]or 0,2))
    print("DONE",sha(dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("sites",nargs="+",type=int)
    args=parser.parse_args()
    for site in args.sites:audit(args.label,site)

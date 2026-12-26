"""Measure paired Magellan sidewalk edges on their actual triangles.
The 1 m USGS elevation grid cannot resolve a sub-metre sidewalk crossfall.
Its point-to-point values are included for context, never as an as-built
width, a wall-height measurement or a verified ADA ramp grade.
"""
import json,sys,math
from pathlib import Path
import numpy as np
import shapely as sp
from road_dem import profiles
from route_crosscheck_retaining import root,read,load_glb_meshes,sha


def paths(folder,origin):
    # Corridors retain the source axis through junction trim where the
    # same way is split across several short running lanes.
    groups={}
    for corridor in read(folder,"network")["corridors"]:
        for way in corridor["source_way_ids"]:
            if way not in {"8919919","29496465"}:continue
            q=(np.asarray(corridor["points"])-origin[[0,2]])*[1,-1]
            groups.setdefault(way,[]).append(sp.LineString(q))
    return {way:sp.union_all(lines) for way,lines in groups.items()}


def sidewalks(folder):
    faces=[]
    ids=[]
    for stem in ("street","horizon"):
        for mesh in load_glb_meshes(folder/(stem+".glb")).values():
            if mesh["tag"].removeprefix("halo_")!="sidewalk":continue
            tri=mesh["pos"][mesh["tris"]].astype(float)
            faces.extend(tri)
            ids.extend([f"{stem}:{i}"for i in range(len(tri))])
    faces=np.array(faces)
    poly=sp.polygons(faces[:,:,:2])
    keep=sp.area(poly)>0.
    return faces[keep],np.array(ids)[keep],poly[keep]


def paired_edges(folder,wall,step):
    origin=np.array(read(folder,"metadata")["origin_game_xyz"])
    lines=paths(folder,origin)
    tri,ids,polys=sidewalks(folder)
    tree=sp.STRtree(polys)
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    def height(i,q):
        return float(tri[i,0,2]-(q-tri[i,0,:2])@normal[i,:2]/normal[i,2])
    wall=sp.LineString(wall["enu_xy_m"])
    rows=[]
    for station in np.arange(0.,wall.length,step):
        q=np.array(wall.interpolate(station).coords[0])
        a,b=[np.asarray(wall.interpolate(station+c).coords[0])for c in (-.05,.05)]
        if station<.05:a=q
        direction=(b-a)/np.linalg.norm(b-a)
        perp=np.array([-direction[1],direction[0]])
        transect=sp.LineString([q-16*perp,q+16*perp])
        roads=[]
        for way,line in lines.items():
            hit=transect.intersection(line)
            if hit.geom_type!="Point" or hit.is_empty:continue
            roads.append((float((np.asarray(hit.coords[0])-q)@perp),way))
        if len(roads)!=2:continue
        roads.sort()
        lo,hi=roads[0][0],roads[1][0]
        if hi-lo>14.:continue
        sections=[]
        for i in tree.query(transect,predicate="intersects"):
            clipped=transect.intersection(polys[i])
            if clipped.geom_type!="LineString" or clipped.length<1.e-8:continue
            ends=np.asarray(clipped.coords)[[0,-1]]
            cuts=(ends-q)@perp
            vals=sorted((float(cuts[k]),height(i,ends[k]),str(ids[i]))for k in range(2))
            if vals[0][0]<lo or vals[1][0]>hi:continue
            sections.append(vals)
        groups=[]
        for pair in sorted(sections):
            if groups and pair[0][0]<=groups[-1][1][0]+1.e-6:
                if pair[1][0]>groups[-1][1][0]:groups[-1][1]=pair[1]
            else:groups.append(pair)
        if len(groups)!=2:continue
        sides=[]
        for (road,way),pair in zip(roads,groups):
            nearest,far=sorted(pair,key=lambda e:abs(e[0]-road))
            width=abs(far[0]-nearest[0])
            if width<.05 or width>2.:continue
            edges=np.asarray([q+perp*e[0]for e in (nearest,far)])
            z0,z1=nearest[1]+origin[1],far[1]+origin[1]
            sides.append(dict(way=way,curb_xy_m=edges[0].tolist(),inside_xy_m=edges[1].tolist(),
                 curb_y_m=z0,inside_y_m=z1,crossfall_pct=100.*(z1-z0)/width,width_m=width,
                 curb_face=nearest[2],inside_face=far[2],curb_offset_m=nearest[0],inside_offset_m=far[0]))
        if len(sides)!=2:continue
        rows.append(dict(station_m=float(station),wall_xy_m=q.tolist(),sides=sides,
                         gap_m=groups[1][0][0]-groups[0][1][0],
                         wall_within_gap=groups[0][1][0]<=0.<=groups[1][0][0]))
    return rows


def main(label="wing7"):
    folder=root/"check"/label/"place_03"
    record=root/"records/retainingWalls/place_03.retaining.json"
    source=json.loads(record.read_bytes())
    wall,=source["walls"]
    rows=paired_edges(folder,wall,.5)
    metadata=read(folder,"metadata")
    origin=np.asarray(metadata["origin_game_xyz"])[[0,2]]
    unrolled=[r for row in rows for r in row["sides"]]
    xy=np.asarray([[s["curb_xy_m"],s["inside_xy_m"]]for s in unrolled])
    survey,meta=profiles("place_03",xy.reshape(-1,2)*[1,-1]+origin)
    for side,(zp,zq) in zip(unrolled,survey.reshape(-1,2)):
        if not np.isfinite([zp,zq]).all():continue
        side.update(survey_curb_y_m=zp-1.519,survey_inside_y_m=zq-1.519,
                    survey_gradient_pct=100.*(zq-zp)/side["width_m"])
    runs=[]
    for row in rows:
        station=row["station_m"]
        inside=row["wall_within_gap"]
        if not runs or station-runs[-1]["end_m"]>.500001 or inside!=runs[-1]["within_gap"]:
            runs.append(dict(start_m=station,end_m=station,within_gap=inside,paired_samples=0))
        runs[-1].update(end_m=station,paired_samples=runs[-1]["paired_samples"]+1)
        row["in_core"]=bool(np.linalg.norm(row["wall_xy_m"])<=metadata["radius_m"])
    data=dict(label=label,way_id=wall["way_id"],record_sha256=sha(record),
              street_sha256=sha(folder/"street.glb"),horizon_sha256=sha(folder/"horizon.glb"),
              source=meta,vertical_offset_m=-1.519,step_m=.5,
              measurement="Exact line cross-sections perpendicular to the mapped wall. USGS 1 m grid cannot resolve sub-metre sidewalk gradients.",
              runs=runs,samples=rows)
    file=root/f"logs/route-crosscheck-retaining-edges-{label}-03.json"
    file.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print("paired sections",len(rows),"inside gap",sum(row["wall_within_gap"]for row in rows))
    print("paired intervals",[(q["start_m"],q["end_m"],q["within_gap"])for q in runs])
    for way in ("8919919","29496465"):
        selected=[r for r in unrolled if r["way"]==way]
        for key in ("width_m","crossfall_pct","survey_gradient_pct","curb_y_m","inside_y_m"):
            vals=[r[key]for r in selected if key in r]
            print(way,key,np.round(np.percentile(vals,[0,5,50,95,100]),3))
    print("DONE",sha(file))


if __name__=="__main__":main(*sys.argv[1:])

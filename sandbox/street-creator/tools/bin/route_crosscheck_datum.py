"""Attribute a detached path's vertical discrepancies to grid, contact and lift.

Take ordinates both at each station and at its three emitted triangle corners.
The difference between these two interpolants isolates triangle sampling error.
"""
import argparse,json
import numpy as np
import shapely as sp
from route_crosscheck_paths import Mesh,root,read,sha
from level_sections import Grid


def audit(label,site,ids):
    folder=root/"check"/label/f"place_{site:02}"
    proof=root/f"logs/route-crosscheck-paths-{label}-{site:02}.json"
    paths=json.loads(proof.read_bytes())
    grid=Grid(read(folder,"elevation"))
    origin=np.asarray(read(folder,"metadata")["origin_game_xyz"])
    mesh=Mesh(folder)
    core=paths["radius_m"]
    lift=4*.152
    rows=[]
    for path in paths["paths"]:
        if path["index"]not in ids:continue
        stations=[row for row in path["samples"] if row["surface_triplet"]]
        xy=np.asarray([r["xy_m"] for r in stations])
        contacts=mesh.sample(np.repeat(xy[:,None,:],3,axis=1))[1][:,0]
        faces=mesh.faces[contacts]
        weights=np.linalg.solve(np.concatenate((faces[:,:,:2].transpose(0,2,1),
            np.ones((len(faces),1,3))),axis=1),np.column_stack((xy,np.ones(len(xy))))[:,:,None])[:,:,0]
        center=grid.map(xy*[1,-1]+origin[[0,2]])@grid.raw
        corner=grid.map(faces[:,:,:2].reshape(-1,2)*[1,-1]+origin[[0,2]])@grid.raw
        local=corner.reshape(-1,3)
        rendered=faces[:,:,2]+origin[1]
        z=np.sum(rendered*weights,axis=1)
        delta=np.sum((rendered-local-lift)*weights,axis=1)
        interp=np.sum(local*weights,axis=1)-center
        assert np.max(np.abs(z-(center+lift+delta+interp)))<1e-7
        assert np.max(np.abs(z-np.array([r["heights_m"][1]for r in stations])))<1e-7
        samples=[]
        for j,r in enumerate(stations):
            if r["survey_m"][1] is None:continue
            samples.append(dict(station_m=r["station_m"],xy_m=r["xy_m"],in_core=r["in_core"],
                rendered_m=z[j],survey_m=r["survey_m"][1],grid_m=center[j],
                corner_grid_m=local[j].tolist(),corner_surface_m=rendered[j].tolist(),
                triangle=r["contacts"][1],weights=weights[j].tolist(),nominal_lift_m=lift,
                triangle_interpolation_m=interp[j],local_adjustment_m=delta[j],
                difference_m=z[j]-r["survey_m"][1],running_pct=r.get("running_pct"),
                survey_running_pct=r.get("survey_running_pct")))
        rows.append(dict(corridor=path["index"],ways=path["ways"],samples=samples))
        selected=[r for r in samples if r["in_core"]]
        if not selected:continue
        peak=max(selected,key=lambda r:abs(r["difference_m"]))
        print(path["index"],path["ways"],"largest difference",round(peak["difference_m"],3),"at",peak["station_m"],
              "grid",round(peak["grid_m"]-peak["survey_m"],3),"lift",lift,"triangle interpolation",
              round(peak["triangle_interpolation_m"],3),"local",round(peak["local_adjustment_m"],3))
    target=root/f"logs/route-crosscheck-datum-{label}-{site:02}.json"
    target.write_text(json.dumps(dict(label=label,site=site,core_m=core,path_proof_sha256=sha(proof),
        grid_sha256=sha(folder/"elevation.json"),paths=rows),allow_nan=False,separators=(",",":"))+"\n")
    print("DONE",sha(target))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("site",type=int)
    parser.add_argument("ids",nargs="+",type=int)
    args=parser.parse_args()
    audit(args.label,args.site,args.ids)

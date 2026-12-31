"""Cross-sections of emitted pavement against municipal curbs and source branches."""
import json,sys
from pathlib import Path
import numpy as np
import shapely as sp
from swept_vehicle import Street,root,read,unit,normal,length


def survey(label):
    x=Street(label,3)
    data=json.loads((root/"logs/route-crosscheck-armfit-source03.json").read_bytes())
    raw=json.loads((root/"logs/reference_nodes_03.json").read_bytes())
    ways={r["id"]:r for r in raw["ways"]}
    net=read(x.folder,"network")
    result={}
    for key,trace in data["ways"].items():
        line=sp.LineString(ways[key]["xy"])
        rows=[]
        for s in trace["observations"]:
            d=s["station_m"]
            q=np.array(s["point"])
            side=normal(unit(np.array(line.interpolate(d+.5).coords[0])-np.array(line.interpolate(d-.5).coords[0])))
            edge=sp.LineString([q-s["right_m"]*side,q+s["left_m"]*side])
            hit=x.road.intersection(sp.LineString([q-side*10.,q+side*10.]))
            spans=[np.array(h.coords) for h in sp.get_parts(hit) if h.geom_type=="LineString"]
            own=[(r-q)@side for r in spans if sp.LineString(r).distance(sp.Point(q))<.01]
            if not own:
                rows.append(dict(s=d,actual_width_m=0.,observed_m=s["width_m"],missing_m=s["width_m"],overrun_m=0.))
                continue
            lo=min(r.min() for r in own)
            hi=max(r.max() for r in own)
            rows.append(dict(s=d,actual_width_m=float(hi-lo),observed_m=s["width_m"],
                              missing_m=float(edge.difference(x.road).length),
                              overrun_m=float(max(0.,-lo-s["right_m"])+max(0.,hi-s["left_m"]))))
        sections=[c for c in net["corridors"] if key in c["source_way_ids"]]
        assert sections
        print(key,"lanes",[(c["lanes"],c["oneway"],len(c["points"]),round(float(length(np.diff(c["points"],axis=0)).sum()),2))for c in sections],
              "p50 observed/emitted",np.round(np.median([[r["observed_m"],r["actual_width_m"]]for r in rows],axis=0),3),
              "p50 missing/overrun",np.round(np.median([[r["missing_m"],r["overrun_m"]]for r in rows],axis=0),3))
        result[key]=dict(section_ids=[c["id"]for c in sections],rows=rows)
    path=root/f"logs/route-crosscheck-armcheck-{label}-03.json"
    path.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
    print("DONE")


if __name__=="__main__":survey(sys.argv[1])

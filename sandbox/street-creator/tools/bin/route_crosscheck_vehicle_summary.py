"""Aggregate the nominal sedan envelope ledger without conflating access claims."""
import argparse, json
from collections import Counter
from swept_vehicle import root

def overview(label):
    summary=[]
    all_modes=Counter()
    for site in range(1,7):
        path=root/f"logs/route-crosscheck-{label}-{site:02}.json"
        payload=json.loads(path.read_text())
        rows=payload["motions"]
        assert len(rows)==len(set(row["id"] for row in rows))
        counts=Counter(row.get("cause","certified") for row in rows)
        by_mode={mode:Counter(row["status"] for row in rows if row["mode"]==mode)
                 for mode in ("motor","bus_only")}
        all_modes.update((row["mode"],row["status"]) for row in rows)
        clearance=min(row["trajectory"]["clearance"] for row in rows if row["status"]=="certified")
        summary.append(dict(site=site,total=len(rows),certified=counts["certified"],
                            minimum_clearance_m=clearance,categories=dict(counts),by_mode=by_mode,
                            residual_ids=[r["id"] for r in rows if r["status"]!="certified"]))
        print(site,"certified",counts["certified"],"of",len(rows),"min clearance",clearance,
              "residuals",sum(value for key,value in counts.items() if key!="certified"))
    out=root/f"logs/route-crosscheck-{label}-summary.json"
    out.write_text(json.dumps(dict(label=label,scope="nominal 120 m",vehicle="4.85 x 1.84 m sedan",
                                   by_mode={mode:{state:all_modes[(mode,state)] for state in ("certified","unresolved")} for mode in ("motor","bus_only")},
                                   sites=summary),indent=2)+"\n")
    print("All sites",sum(r["certified"] for r in summary),"of",sum(r["total"] for r in summary),
          "physical fits by mode",dict(all_modes))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    overview(parser.parse_args().label)

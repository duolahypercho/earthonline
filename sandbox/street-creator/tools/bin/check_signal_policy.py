"""Replay opposing inward one-way movements on the actual exported lamp clock."""
import argparse, hashlib, json, math, sys, itertools
from pathlib import Path
from stage_walks import BOX, write_json
sys.path.insert(0,str(BOX/'pov/look/scripts/modules'))
import signal_clock

def read(file):
    return json.loads(file.read_bytes())

def frames(row,n):
    result=[None]*n
    for i,(k,state)in enumerate(row["states"]):
        assert 1<=k<=n and (i==0 or row["states"][i-1][0]<k)
        end=row["states"][i+1][0]-1 if i+1<len(row["states"])else n
        result[k-1:end]=[state]*(end-k+1)
    assert all(result)
    return result

def check(folder):
    get=lambda key:read(folder/(key+'.json'))
    network=get("network")
    contract=get("contract")
    camera=get("camera_path")
    clock=signal_clock.schedule(folder,get("props"),camera)
    graph=contract['traffic_graph']
    signals=contract['signal_heads']
    count=len(camera['frames'])
    plans={p['junction_id']:p for p in contract['signal_plans']}
    lamps={int(h['id'].split('_')[-1]):frames(h,count) for h in clock["heads"]}if clock else {}
    witnesses=[]
    for j in network["clusters"]:
        jid=j['id']
        if not j["signalized"] or jid not in plans:continue
        phases=plans[jid]["phases"]
        assert math.isclose(math.fsum(f[k]for f in phases for k in("green_s","yellow_s","all_red_s")),plans[jid]["cycle_s"])
        arms=[]
        enabled=lambda f:set(f["protected_turns"]+f["permissive_turns"]+f['vehicle_movements'])
        for m in j["legs"]:
            c=network["corridors"][m["corridor_idx"]]
            if c["oneway"]=="Both" or (c["oneway"]=="Forward")==m["at_start"]:continue
            ids={l["id"]for l in graph["lanes"] if l['corridor_id']==c["id"] and l['kind'] not in ('BikeOnly','Tramway')}
            arcs={a["id"]for a in graph["turn_arcs"] if a["junction_id"]==jid and a["legal"] and a["from_lane_id"]in ids}
            if not arcs:continue
            heads=[i for i,s in enumerate(signals) if s['junction_id']==jid and ids.intersection(s["lane_ids"])]
            arms.append((c,m,arcs,heads))
        for (a,m,left,ha),(b,o,right,hb) in itertools.combinations(arms,2):
            if sum(x*y for x,y in zip(m['out_dir'],o['out_dir']))>-.5:continue
            pairs=[x for x in graph['conflicts']if any(x['arc_a']in l and x['arc_b']in r for l,r in [(left,right),(right,left)])]
            if not pairs:continue
            for path in left|right:
                assert sum(path in enabled(f)for f in phases)==1,(jid,path)
            active=lambda arcs:{f["id"]for f in phases if enabled(f)&arcs}
            A,B=active(left),active(right)
            assert A and B and A.isdisjoint(B),(jid,A,B)
            for hh,valid in ((ha,A),(hb,B)):
                assert all(valid.issuperset(signals[i]['phase_ids'])for i in hh)
            aa=set(ha)&lamps.keys()
            bb=set(hb)&lamps.keys()
            check={"ways":[a["source_way_ids"],b["source_way_ids"]],"junction":str(jid),
                   "crossing_pairs":len(pairs),"stages":[sorted(A),sorted(B)],
                   "visible_heads":[sorted(aa),sorted(bb)],"frames":0}
            if aa and bb:
                states=lambda group:[any(lamps[i][k].startswith(('green','amber','arrow'))for i in group)for k in range(count)]
                u,v=states(aa),states(bb)
                assert not any(x and y for x,y in zip(u,v)),(jid,"opposing greens")
                check.update(frames=count,vehicle_frames=[sum(u),sum(v)])
            witnesses.append(check)
    return {"site":folder.name,"junctions":len(plans),"frame_count":count,"lamp_count":len(lamps),
            "contract_sha256":hashlib.sha256((folder/"contract.json").read_bytes()).hexdigest(),
            "opposing":witnesses}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--require-split",action="store_true")
    opt=ap.parse_args()
    base=BOX/"check"/opt.label
    result=[check(d)for d in sorted(base.glob("place_*"))]
    assert len(result)==6
    visible=[w for r in result for w in r["opposing"] if w["frames"] and all(w["vehicle_frames"])]
    if opt.require_split:assert visible
    write_json(BOX/"logs"/("phase-test-"+opt.label+".json"),result)
    print("PASS",sum(r["junctions"] for r in result),"plans",sum(r['lamp_count']for r in result),"heads")
    for row in visible:print(row)

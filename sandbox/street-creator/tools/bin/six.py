#!/usr/bin/env python3
"""Run the unchanged geometry tests on a fixed set of street patches."""
import os,sys,json,hashlib,time,subprocess,concurrent.futures as cf
from pathlib import Path
root=Path(__file__).resolve().parents[1]
native=Path(os.environ.get("EO_CREATOR_NATIVE",root/"native")).resolve()
if native not in ((root/"native").resolve(),(root/"creator"/"native").resolve()):
    raise ValueError("Choose an isolated native workspace under this sandbox")
ver=root/"pov/builder/scripts"
sys.path.insert(0,str(ver))
import cpu_verifier as cv
exp=Path(os.environ.get("CARGO_TARGET_DIR",native/"target")).resolve()/"release/examples/street_pov_export"
dest=root/"check"/sys.argv[1]
dest.mkdir(exist_ok=True)
def builder_changes():
    import difflib
    baseline=root/"baseline"
    patch=hashlib.sha256()
    changes={}
    for crate in ("eo-data","eo-streetscape","eo-street"):
        def files(base):
            return {p.relative_to(base) for p in (base/crate).rglob("*") if p.is_file()
                and (p.suffix==".rs" or p.name=="Cargo.toml") and p.name not in {"stress_scan.rs","trace_transition.rs"}}
        for rel in sorted(files(native)|files(baseline)):
            a,b=baseline/rel,native/rel
            old=a.read_bytes() if a.exists() else b""
            new=b.read_bytes() if b.exists() else b""
            if old==new:continue
            changes[str(rel)]={"from_sha256":hashlib.sha256(old).hexdigest() if old else None,
                "to_sha256":hashlib.sha256(new).hexdigest() if new else None}
            for line in difflib.diff_bytes(difflib.unified_diff,old.splitlines(True),new.splitlines(True),
                                            ("a/"+str(rel)).encode(),("b/"+str(rel)).encode()):patch.update(line)
    return patch.hexdigest(),changes
rev,changes=builder_changes()
# A queued release build may replace the target executable while later
# tiles are waiting. Pin the binary by content for the whole group.
digest=hashlib.sha256(exp.read_bytes()).hexdigest()
cache=root/"logs"/"builders"
cache.mkdir(exist_ok=True)
exe=cache/("export-"+digest)
if not exe.exists():
    import shutil,tempfile
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        staged=Path(scratch)/exe.name
        shutil.copy2(exp,staged)
        if hashlib.sha256(staged.read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Builder changed before launch")
        staged.replace(exe)
if hashlib.sha256(exe.read_bytes()).hexdigest()!=digest:
    raise RuntimeError("Stale builder copy")
exp=exe
(dest/"source_hashes.json").write_text(json.dumps({"builder_sources_relative_to_inherited_snapshot":changes,
    "creator":str(native.relative_to(root)),"builder_diff_sha256":rev,"export_binary_sha256":hashlib.sha256(exp.read_bytes()).hexdigest()},indent=2)+"\n")
stamp=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
cases=json.loads((root/"bin/cases.json").read_text())
def one(name):
    t=time.monotonic()
    m=cases[name]
    out=dest/name
    out.mkdir(exist_ok=True)
    x,_,z=m["origin_game_xyz"]
    cmd=[str(exp),"export-place","--cx",str(x),"--cz",str(z),"--radius",str(m["radius_m"]),"--halo",str(m["halo_m"]),"--mode",m["data_mode"],"--category",m["place_category"],"--world-data",os.environ["EO_WORLD_DATA"],"--out",str(out),"--builder-commit",m["builder_commit"],"--builder-diff-sha",rev,"--freeze-ts",stamp]
    observations=root/'records'/os.environ.get('EO_RECORD_SET','')/(name+'.json')
    if observations.is_file():
        side=observations.with_suffix('.restrictions.json')
        if side.is_file():
            evidence=json.loads(side.read_bytes())
            inventory=json.loads(observations.read_bytes())["survey_signs"]
            raw=json.dumps(inventory,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
            if evidence.get('inventory_scope')!='survey_signs' or hashlib.sha256(raw).hexdigest()!=evidence['inventory_sha256']:
                raise ValueError(f"Stale survey turn evidence for {name}")
        stops=observations.with_suffix('.stop_controls.json')
        service=observations.with_suffix('.service_turns.json')
        if stops.is_file() or service.is_file():
            from mode_evidence import check_evidence
            check_evidence(root,observations,stops,service)
        cmd+=['--observations',str(observations)]
        relations=observations.with_suffix('.osm_turns.json')
        if relations.is_file():
            from bind_policy import validate
            validate(root, relations, name)
            cmd+=['--osm-turns',str(relations)]
        (out/"record_hashes.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(observations.parent.glob(name+".*.json"))+[observations]},indent=2)+"\n")
    if name.startswith("canary"): cmd+=["--canary-defect","missing_sidewalk_gap"]
    with (out/"export.log").open("w") as fp:
        res=subprocess.run(cmd,cwd=native,stdout=fp,stderr=subprocess.STDOUT)
    if res.returncode:
        print(name,"export error",(out/"export.log").read_text()[-720:],flush=True)
        return False
    et=time.monotonic()-t
    r=cv.verify_export(out,write_proof_map=True)
    a=json.loads((out/"metadata.json").read_text())
    print(name,r["verdict"],r["failures"],a["validator"]["total_errors"],"errors",a["triangles"]["total"],"tris",round(et,2),"s export",round(time.monotonic()-t,1),"s total",flush=True)
    return (r["verdict"]=="FAIL" and bool(r["failures"])) if name.startswith("canary") else r["verdict"]=="PASS" and not a["validator"]["total_errors"]
names=sys.argv[2:] or list(cases)
with cf.ThreadPoolExecutor(max_workers=2) as pool: passed=list(pool.map(one,names))
print("Checked",sum(passed),"of",len(names),flush=True)
sys.exit(not all(passed))

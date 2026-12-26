"""Run all six forward sweeps and controller checks on one immutable snapshot.
Usage from sandbox root: qa-py/bin/python -B bin/route_crosscheck_suite.py LABEL
The observed service-only path and calibrated bus station trace remain separate
from ordinary driving. No game or Cargo build is involved.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/"logs"
SITES=tuple(str(i) for i in range(1,7))
CONTROLLER=LOG/"route-crosscheck-sandbox-turns"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def snapshot(label):
    names=("street.glb","horizon.glb","contract.json","source.json","props.json","metadata.json")
    return {site:{name:digest(ROOT/"check"/label/f"place_{int(site):02}"/name)for name in names}for site in SITES}


def launch(label,program,*args):
    env=dict(os.environ,EO_TURN_LABEL=label,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    if program=="controller":
        cmd=[str(CONTROLLER),"--nocapture"]
    elif program=="stopped_hatch":
        repo=json.loads((ROOT/"repo.local.json").read_bytes())["asset_root"]
        cmd=[sys.executable,"-B",str(ROOT/"bin/path_audit/stopped_hatch.py"),label,repo]
    elif program=="station":
        cmd=[sys.executable,"-B",str(ROOT/"bin"/"route_crosscheck_station_source.py"),label]
    else:
        cmd=[sys.executable,"-B",str(ROOT/"bin"/f"route_crosscheck_{program}.py"),*args]
    print("launch",program,*args,flush=True)
    r=subprocess.run(cmd,env=env,cwd=ROOT/"bin",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if r.returncode or "Traceback" in r.stdout:
        print(r.stdout,flush=True)
        raise RuntimeError(f"{program} failed")
    if program=="controller" and "2 passed; 0 failed" not in r.stdout:
        raise RuntimeError("controller did not run both tests")
    print(program, r.stdout.strip().splitlines()[-1],flush=True)


def run(label,workers):
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",label),label
    if not CONTROLLER.is_file():raise ValueError("Missing compiled sandbox controller regression executable")
    existing=list(LOG.glob(f"route-crosscheck-*-{label}-*.json"))+list(LOG.glob(f"route-crosscheck-{label}-*.json"))
    if existing:raise ValueError("Proofs already exist for this label. Choose a fresh snapshot label.")
    before=snapshot(label)
    start=time.monotonic()
    def checks(entries):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending=[pool.submit(launch,label,*item) for item in entries]
            for job in pending:job.result()
    checks([("vehicle",label,site)for site in SITES]+[
        ("bus","--label",label,*SITES),("bus_service_audit",label),
        ("measured",label,"3"),("station",)])
    checks([("parking",label),("hatch",label,"3","5"),("hatch",label,"3","5","--fleet"),
            ("catalogue",label),("controller",),("overhangs",label,"centerLock"),
            ("vehicle_summary",label)])
    checks([("measured",label,"3","--verify"),("playback",label,"centerLock"),("replay",label)])
    launch(label,"reversal_limits",label)
    launch(label,"stopped_hatch",label)
    if before!=snapshot(label):raise RuntimeError("Scene changed during audit")
    launch(label,"final",label)
    proof=LOG/f"route-crosscheck-final-{label}.json"
    data=json.loads(proof.read_bytes())
    assert data["matched_gtfs_shape_site_pairs"]==68
    assert data["directed_bus_candidates"]==22 and data["service_only_paths"]==1
    assert data["measured_import"]["restored_nonreversals"]>0
    turns=data["turn_replay"]
    assert turns["catalogue_sedan_fit"]+turns["control_checked_hatch_only"]==turns["total"]
    compact=LOG/"path_audit"/f"{label}_stopped_hatch.json"
    assert turns["compact_trace_sha256"]==digest(compact)
    limits=LOG/f"route-crosscheck-reversal-limits-{label}.json"
    result=dict(label=label,source_hashes=before,controller_sha256=digest(CONTROLLER),
                reversal_limits_sha256=digest(limits),stopped_compact_sha256=digest(compact),
                proof_sha256=digest(proof),elapsed_s=round(time.monotonic()-start,2),workers=workers)
    target=LOG/f"route-crosscheck-suite-{label}.json"
    target.write_text(json.dumps(result,indent=2)+"\n")
    print("COMPLETE",proof.name,digest(proof),result["elapsed_s"],"seconds")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    parser.add_argument("--check-inputs",action="store_true")
    args=parser.parse_args()
    if args.check_inputs:
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.label)
        files=snapshot(args.label)
        print(len(files),"sites",sum(map(len,files.values())),"source hashes",digest(CONTROLLER))
    else:run(args.label,args.workers)

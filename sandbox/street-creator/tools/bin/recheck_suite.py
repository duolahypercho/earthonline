"""Run the six-site route suite in a private scratch root, with the smoothB bus.

From the sandbox root run qa-py/bin/python -B bin/recheck_suite.py LABEL --workers 2.
The corresponding recheck_bus.py proof must exist. No production logs are written.
"""
import argparse
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import shapely as sp
from scipy.interpolate import CubicSpline, PchipInterpolator

import recheck_bus as bus

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/"logs/vehicle_second_look"
LEGACY = ROOT/"native/eo-sim/examples/sandbox_turns.rs"
CACHE = ROOT/"native/target/release/build"
SOURCES = ("street.glb", "horizon.glb", "contract.json", "network.json",
           "source.json", "props.json", "metadata.json", "camera_path.json")
FILES = ("station", "contacts", "overhangs", "playback")


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("Unexpected version of the original gate: "+old)
    return text.replace(old, new)


def compile_controller(stage, forbidden):
    # The original executable embeds the live sandbox at compile time.
    # Build its two tests from the same source against cached EO libraries
    # with a private root. Retain the legal-turn regressions. When the 05
    # rule is closed, test both corresponding departures for exclusion.
    source = LEGACY.read_text()
    if forbidden:
        old = """    check(
        &root
            .join(configured.as_deref().unwrap_or("joinedFronts"))
            .join("place_05/contract.json"),
        &[515467836222444906],
    )?;"""
        new = """    let path = root.join(configured.as_deref().context("missing export label")?)
        .join("place_05/contract.json");
    let contract = read(&path)?;
    let standard = Standards::parse(include_bytes!(
        "../../../scripts/world-data/sources/california-street-standards.json"
    ))?;
    let dims = StreetDims::from_standards(&standard)?;
    let mut net = Network::new(SignalTiming::from_standards(&standard)?);
    let map = net.add_contract(&contract, &dims);
    for id in [515467836222444906u64, 1856192322849229623u64] {
        let arc = contract.traffic_graph.turn_arcs.iter().find(|a| a.id == id)
            .context("missing prohibited reversal")?;
        ensure!(!arc.legal && arc.movement == TurnMovement::UTurn);
        let from = map[&arc.from_lane_id];
        let to = map[&arc.to_lane_id];
        for (idx, link) in net.lanes[from as usize].links.iter().enumerate() {
            if link.to == to {
                ensure!(!link.legal && !net.link_reachable(from, idx, 0.)
                    && net.plan_from_arc(from, idx, 0.).is_none());
            }
        }
        if let Some(route) = find_lane_route(&net, from, 0., to, 0., 4.85, 1.84, 1024) {
            let link = &net.lanes[from as usize].links[route.steps[0].next_link as usize];
            ensure!(link.to != to, "prohibited departure {id}");
        }
        println!("prohibited reversal {id} unavailable");
    }"""
        source = replace(source, old, new)
    path = stage/"native/eo-sim/examples/sandbox_turns.rs"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    cmd = ["rustc", "--test", "--edition=2024", "-C", "opt-level=1", str(path),
           "-o", str(stage/"logs/route-crosscheck-sandbox-turns")]
    # Pin the available matching cached library set. Do not build Cargo
    # targets or change existing EO binaries.
    libs = {"eo-sim":"fab3ef4cb8af0a48","serde":"31989b8e1cc98a2d",
            "serde_json":"18501d22cfdd4fd2","anyhow":"579a7ad8308cc531"}
    for name, tag in libs.items():
        crate = name.replace("-", "_")
        lib = CACHE/name/tag/"out"/f"lib{crate}-{tag}.rlib"
        assert lib.is_file(), lib
        cmd.extend(["--extern", f"{crate}={lib}"])
    for p in sorted(CACHE.glob("*/*/out")):
        cmd.extend(["-L", f"dependency={p}"])
    env = dict(os.environ, CARGO_MANIFEST_DIR=str(path.parents[1]))
    run = subprocess.run(cmd,cwd=stage,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[:4000])
    print("PRIVATE CONTROLLER READY", flush=True)


def restricted(label):
    folder = ROOT/"check"/label/"place_05"
    graph = bus.read(folder/"contract.json")["traffic_graph"]
    arcs = {a["id"]:a for a in graph["turn_arcs"]}
    target = [arcs[k] for k in (515467836222444906, 1856192322849229623)]
    assert all(a["movement"] == "UTurn" for a in target)
    if all(a["legal"] for a in target):
        return False
    assert all(not a["legal"] for a in target)
    rows = bus.read(folder/"source.json")["turn_restrictions"]
    rule = next(r for r in rows if r["id"] == "osm-turn:17167487")
    assert not rule["only"] and rule["via_id"] == 65349054
    lanes = {l["id"]:l for l in graph["lanes"]}
    assert all(lanes[a["from_lane_id"]]["way_id"] == rule["from_way"] and
               lanes[a["to_lane_id"]]["way_id"] == rule["to_way"] for a in target)
    assert (rule["from_way"],rule["to_way"]) == ("23968622","26943549")
    return True


def dense(street, path):
    from route_crosscheck_bus import vehicle
    source = bus.read(ROOT/"logs/route-crosscheck-station-centerLock-sixWalks-03.json")
    q0, h0 = np.array(source["rear_axles"]), np.array(source["headings"])
    length = bus.length
    station = np.r_[0.,np.cumsum(length(np.diff(q0, axis=0)))]
    trial = np.load(WORK/"smooth_trialB2.npz")
    knots, coef = trial["knots"], trial["c"]
    angle = np.interp(knots,station,np.unwrap(np.arctan2(h0[:,1],h0[:,0])))
    normals = np.column_stack([-np.sin(angle),np.cos(angle)])
    guide = CubicSpline(station,q0)(knots)
    curve = CubicSpline(knots,guide+normals*coef[:,None],bc_type=((1,h0[0]),(1,h0[-1])))
    anchors = np.array([0,96,218,434])
    grid = np.linspace(0.,station[-1],18001)
    distance = np.r_[0.,np.cumsum(length(np.diff(curve(grid), axis=0)))]
    clock = np.interp(station,station[anchors],np.interp(station[anchors],grid,distance))
    clock[0],clock[-1] = 0.,distance[-1]
    param = PchipInterpolator(distance,grid)(clock)
    param[anchors] = station[anchors]
    q = curve(param)
    h = bus.unit(curve(param,1))
    assert np.max(length(q[anchors]-q0[anchors]))<1e-8
    assert np.max(length(h[anchors]-h0[anchors]))<2e-6
    q[anchors],h[anchors] = q0[anchors],h0[anchors]
    assert np.allclose(q,path["rear_axles"],rtol=0.,atol=1e-8)
    assert np.allclose(h,path["headings"],rtol=0.,atol=1e-8)
    points = np.interp(np.arange(3473)/8.,np.arange(435),param)
    q,h = curve(points),bus.unit(curve(points,1))
    q[anchors*8],h[anchors*8] = q0[anchors],h0[anchors]
    record, body, _, wheels = vehicle()
    rear, parts = bus.glb_parts()
    raw = np.vstack([v.reshape(-1,3) for n,v in parts if not n.startswith("Tyre_")])
    low = raw[raw[:,1]<.36][:,[2,0]] - [rear[2],0.]
    shape = np.asarray(sp.convex_hull(sp.multipoints(np.vstack([body,low]))).exterior.coords)[:-1]
    yaw = np.unwrap(np.arctan2(h[:,1],h[:,0]))
    arc = np.r_[0.,np.cumsum(length(np.diff(q,axis=0)))]
    peak = float(np.degrees(np.arctan(record["wheelbase"]*abs(np.gradient(yaw,arc)).max())))
    assert peak < 45.
    # The full line and hull coverage checks use the latest GLBs and post
    # proxies. Index the boundary segments to avoid quadratic distance work.
    edges = sp.get_parts(street.allowed.boundary)
    tree = sp.STRtree(edges)
    def measure(profile,tyres=False):
        f = bus.footprints(q,h,profile)
        spans = np.stack([f[:-1],f[1:]],axis=2)
        areas = sp.linestrings(spans).ravel() if tyres else sp.convex_hull(
            sp.multipoints(spans.reshape(len(q)-1,-1,2)))
        assert sp.covers(street.allowed,areas).all()
        _,gap = tree.query_nearest(areas,return_distance=True,all_matches=False)
        assert gap.min()>0
        return dict(outside_m2=0.,clearance_m=float(gap.min()),intervals=len(q)-1)
    sweep = dict(body=measure(body),low_body=measure(shape),outer_wheels=measure(wheels,True))
    return dict(samples=len(q),peak_steering_deg=peak,sweep=sweep)


def bus_check(stage,label):
    # Load the independent hash-bound proof, then reproduce the same
    # station and tyre solution against this export in the private root.
    from unittest.mock import patch
    original = WORK/label
    report = bus.read(original/"recheck.json")
    assert report["label"]==label
    assert all(bus.sha(ROOT/"check"/label/"place_03"/k)==v for k,v in report["inputs"].items())
    assert all(bus.sha(original/k)==v for k,v in report["products"].items())
    assert set(report["products"])=={bus.file_name(k,label) for k in FILES}
    assert report["source_playback_sha256"]==bus.sha(bus.source("playback"))
    path=bus.read(original/bus.file_name("station",label))
    route=bus.read(original/bus.file_name("playback",label))
    assert route["motion_sha256"]==bus.sha(original/bus.file_name("station",label))
    assert route["contact_sha256"]==bus.sha(original/bus.file_name("contacts",label))
    assert route["overhang_sha256"]==bus.sha(original/bus.file_name("overhangs",label))
    assert path["source_sha256"]==bus.sha(bus.source("station"))
    street = bus.Street(label,3)
    q,h = np.array(path["rear_axles"]),np.array(path["headings"])
    assert bus.route_check(street,q,h)==report["path"]
    trace = dense(street,path)
    bus.write(stage/"logs"/f"route-crosscheck-dense-{label}-03.json",trace)
    print("DENSE",trace,flush=True)
    # A real new solve of the 435 pose x 6 contact matrix, not a stale
    # hash substitution. Recheck the independently measured overhang.
    folder=ROOT/"check"/label/"place_03"
    parts=bus.glb_parts()
    record=bus.vehicle()[0]
    assert record==path["robot"]==route["vehicle"]
    logs=stage/"logs"
    shutil.copyfile(original/bus.file_name("station",label),logs/bus.file_name("station",label))
    ground, field=bus.fit(folder,label,stage,parts,record)
    assert bus.sha(logs/bus.file_name("contacts",label))==route["contact_sha256"]
    upper=bus.overhangs(path,ground,field,parts)
    bus.write(logs/bus.file_name("overhangs",label),upper)
    assert bus.sha(logs/bus.file_name("overhangs",label))==route["overhang_sha256"]
    assert bus.playback(label,folder,logs,path,ground,upper)==route
    assert bus.sha(logs/bus.file_name("playback",label))==bus.sha(original/bus.file_name("playback",label))
    for key,limit in (("tread_gap_m",.012),("suspension_m",.075),("correction_m",.02),("axle_error_m",.0045)):
        assert report["rolling"][key]<limit
    assert report["camera"]["frames"]==450 and report["camera"]["occluded_center_rays"]==0
    assert report["camera"]["max_ndc"]<.96 and report["camera"]["nearest_depth_m"]>1.
    # Keep the original sweep packaging and overhang gates independent
    # of the accepted smoothB quartet in the same scratch directory.
    alias = lambda k: logs/bus.file_name(k,label).replace("-smoothB-","-legacyAudit-")
    shutil.copyfile(logs/bus.file_name("station",label),alias("station"))
    bus.write(alias("contacts"),dict(ground,source=alias("station").name))
    print("STATION",label,"verified all four source records",flush=True)


def create(stage,label,forbidden):
    # Source inputs are linked for read access. All scripts and every
    # output file live in this private root. Never link the original logs.
    for d in ("check","records","pov","scripts"):
        (stage/d).symlink_to(ROOT/d,target_is_directory=True)
    for d in ("eo-player","eo-agents"):
        (stage/"native").mkdir(exist_ok=True)
        (stage/"native"/d).symlink_to(ROOT/"native"/d,target_is_directory=True)
    shutil.copyfile(ROOT/"repo.local.json",stage/"repo.local.json")
    for d in ("bin","bin/plates_review","bin/path_audit","logs","logs/path_audit"):
        (stage/d).mkdir()
    for d in ("bin","bin/plates_review","bin/path_audit"):
        for p in (ROOT/d).glob("*.py"):
            shutil.copyfile(p,stage/d/p.name)
    inputs = ["route-crosscheck-muni.json","route-crosscheck-station-fit10-branch-03.json",
              "sedan-crossRefit-01.json"]+[f"sedan-calibrated-{i:02d}.json" for i in range(2,7)]
    for name in inputs:
        shutil.copyfile(ROOT/"logs"/name,stage/"logs"/name)
    target=stage/"bin/route_crosscheck_station_source.py"
    target.write_text(
        "import sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT/'bin')!r})\n"
        "from recheck_suite import bus_check\n"
        "def station_for(key,label):return label\n"
        "if __name__ == '__main__':bus_check(Path(__file__).resolve().parents[1],sys.argv[1])\n")
    suite=stage/"bin/route_crosscheck_suite.py"
    script=replace(suite.read_text(),'"centerLock"','"legacyAudit"',2)
    # The bus adapter already recalculates overhangs and packages a
    # hash-checked playback. Run the original packaging and upper-clearance
    # tests again in a separate verification root to retain those gates.
    suite.write_text(script)
    final=stage/"bin/route_crosscheck_final.py"
    final.write_text(replace(final.read_text(),"playback-centerLock-","playback-smoothB-"))
    if forbidden:
        replay=stage/"bin/route_crosscheck_replay.py"
        replay.write_text(replace(replay.read_text(),'    (5,"joinedFronts",515467836222444906),\n',""))
        stop=stage/"bin/path_audit/stopped_hatch.py"
        stop.write_text(replace(stop.read_text(),", (5, 515467836222444906)",""))
    # Use the previous certified lane IDs only as candidates. Never
    # substitute an old path, model clearance, or legal status.
    prior=WORK/"suite-sourced2"
    if prior.is_dir():
        manifest=bus.read(prior/"proof.json")
        assert manifest["label"]=="sourced2"
        assert bus.sha(ROOT/"logs/route-crosscheck-muni.json")==manifest["results"]["route-crosscheck-muni.json"]
        for i in range(1,7):
            name=f"route-crosscheck-bus-sourced2-{i:02d}.json"
            assert bus.sha(prior/name)==manifest["results"][name]
            shutil.copyfile(prior/name,stage/"logs"/f"prior-traversals-{i:02d}.json")
        tool=stage/"bin/route_crosscheck_bus.py"
        script=replace(tool.read_text(),"from route_crosscheck_bus_map import Map, segment, interpolate",
                       "from route_crosscheck_bus_map import segment, interpolate\nfrom recheck_bus_routes import ReviewedMap as Map")
        script=replace(script,"            ids,line,offset=m.route(v)",
                       "            m.shapes=item[\"shapes\"]\n            ids,line,offset=m.route(v)")
        tool.write_text(script)
    compile_controller(stage,forbidden)


def snapshot(label):
    return {f"{i:02d}/{name}":bus.sha(ROOT/"check"/label/f"place_{i:02d}"/name)
            for i in range(1,7) for name in SOURCES}


def run(label,workers):
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",label)
    assert __debug__
    output=WORK/("suite-"+label)
    if output.exists():
        raise FileExistsError(output)
    before=snapshot(label)
    assert (WORK/label/"recheck.json").is_file()
    forbidden=restricted(label)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        stage=Path(temp)
        create(stage,label,forbidden)
        logs=stage/"logs"
        cmd=[sys.executable,"-B",str(stage/"bin/route_crosscheck_suite.py"),label,"--workers",str(workers)]
        p=subprocess.run(cmd,cwd=stage)
        if p.returncode:
            raise RuntimeError("The isolated gate failed. See the preceding diagnostic.")
        assert snapshot(label)==before
        final=bus.read(logs/f"route-crosscheck-final-{label}.json")
        summary=bus.read(logs/f"route-crosscheck-suite-{label}.json")
        s=bus.read(WORK/label/"recheck.json")
        if forbidden:
            assert all(x["site"]!=5 for x in final["unresolved"])
            assert all(int(x["id"]) not in (515467836222444906,1856192322849229623)
                       for x in bus.read(logs/f"route-crosscheck-{label}-05.json")["motions"])
        assert final["station_03"]["poses"]==435
        for k in FILES:
            f=bus.file_name(k,label)
            assert bus.sha(logs/f)==s["products"][f],f
        proof=dict(label=label,inputs=before,series="smoothB",bus_sha256=s["products"][bus.file_name("playback",label)],
            controller_source_sha256=bus.sha(LEGACY),controller_adapter_sha256=bus.sha(stage/"native/eo-sim/examples/sandbox_turns.rs"),
            excluded_restrictions=[515467836222444906,1856192322849229623] if forbidden else [],
            evidence=summary,results={str(p.relative_to(logs)):bus.sha(p) for p in logs.rglob("*.json")})
        bus.write(logs/"proof.json",proof)
        logs.rename(output)
        print("PASS",output,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=ap.parse_args()
    run(args.label,args.workers)

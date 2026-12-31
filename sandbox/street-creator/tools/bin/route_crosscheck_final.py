"""Aggregate one label without treating route-specific turns as car exits."""
from collections import Counter
from pathlib import Path
import json,sys,hashlib
from swept_vehicle import read,root
from route_crosscheck_replay import sha


def compact_reversals(label, residuals):
    trace=root/"logs/path_audit"/f"{label}_stopped_hatch.json"
    motion=json.loads(trace.read_bytes())
    assert motion["label"]==label
    repo=Path(json.loads((root/"repo.local.json").read_bytes())["asset_root"])
    for source in (motion["profile"],motion["rack"]):
        assert source["source_sha256"]==sha(root/source["source"])
    assert motion["asset"]["sha256"]==sha(repo/"public"/motion["asset"]["url"].lstrip("/"))
    entries={(s["site"],str(s["arc"])):s for s in motion["results"]}
    assert len(entries)==len(motion["results"])==len(residuals)
    for row in residuals:
        motion_case=entries[row["site"],row["id"]]
        folder=root/"check"/label/f"place_{row['site']:02}"
        files=motion_case["hashes"]
        assert set(files)=={"street.glb","horizon.glb","contract.json","props.json","network.json","source.json"}
        assert all(sha(folder/file)==expected for file,expected in files.items())
        graph=read(folder,"contract")["traffic_graph"]
        arc=next(a for a in graph["turn_arcs"] if str(a["id"])==row["id"])
        assert arc["legal"] and arc["movement"]=="UTurn" and motion_case["source_permission"]
        lane_pair=[arc[k] for k in ("from_lane_id","to_lane_id")]
        assert lane_pair==[motion_case[k] for k in ("from_lane_id","to_lane_id")]
        assert motion_case["min_radius_m"]>=motion["profile"]["min_rear_radius_m"]
        assert 0<motion_case["peak_steering_rate_rad_s"]<=motion["rack"]["max_rate_rad_s"]
        assert len(motion_case["axle_xy"])==len(motion_case["heading_xy"])==motion_case["samples"]
        assert min(motion_case["tyre_margin_m"])>0 and max(motion_case["tyre_off_m"])==0
        bounds=motion_case["visual_envelopes"]
        assert set(bounds)=={"shell","left_mirror","right_mirror"}
        assert bounds["shell"]["raw_open_area_m2"]==0 and bounds["shell"]["raw_clearance_m"]>0
        assert min(v["clearance_m"] for v in bounds.values())>0
        controls=motion_case["controls"]
        assert [c["lane"] for c in controls]==lane_pair
        for c in controls:
            assert c["visual_lane_edge_m"]>0 and c["release"]
            if c["control"]=="Uncontrolled":continue
            assert c["modeled_line_margin_m"]>0 and c["required_speed_mps"]==0.
            assert c.get("whole_sweep_line_margin_m",c["modeled_line_margin_m"])>0
            for b in c["painted_bars"]:
                assert min(b["upstream_edge_margin_m"],b["painted_gap_m"])>0
        row["compact_sweep"]=dict(street=motion_case["street"],controls=controls,
            tyre_margin_m=min(motion_case["tyre_margin_m"]),shell_raw_m=bounds["shell"]["raw_clearance_m"],
            mirror_min_m=min(bounds[k]["clearance_m"] for k in ("left_mirror","right_mirror")),
            mirror_open_area_m2=sum(bounds[k]["raw_open_area_m2"] for k in ("left_mirror","right_mirror")),
            distance_m=motion_case["distance_m"],samples=motion_case["samples"])
    return trace


def proof(label):
    def file(name):
        return json.loads((root/"logs"/name).read_bytes())
    archive=file("route-crosscheck-muni.json")
    motion=file(f"route-crosscheck-{label}-summary.json")
    linked=file(f"route-crosscheck-zoo-loop-{label}.json")
    service=linked["service"]
    assert service["feed_sha256"]==archive["sha256"]
    linked_fit=linked["linked"]
    assert linked_fit["body"]["outside_m2"]==linked_fit["model"]["outside_m2"]==0.
    assert max(linked_fit["tyres_m"])==0. and linked_fit["peak_steer_deg"]<45.
    residuals=[]
    ordinary=0
    count=0
    summary=[]
    for site in range(1,7):
        folder=root/"check"/label/f"place_{site:02}"
        graph=read(folder,"contract")["traffic_graph"]
        turns=graph["turn_arcs"]
        service_ids={a["arc_id"] for a in graph.get("service_movements",[])}
        assert all(not t["legal"] for t in turns if t["id"] in service_ids)
        sedans=file(f"route-crosscheck-{label}-{site:02}.json")["motions"]
        assert not ({int(t["id"])for t in sedans}&service_ids)
        failed=[q for q in sedans if q["status"]=="unresolved"]
        residuals.extend(dict(site=site,id=q["id"],movement=q["movement"],cause=q.get("cause"),
                 from_way=q["inbound"],to_way=q["outbound"],terminal=q.get("terminal"))for q in failed)
        buses=file(f"route-crosscheck-bus-{label}-{site:02}.json")["traversals"]
        source=archive["sites"][str(site)]
        observed={s for t in source for s in t["shapes"]}
        served={s for b in buses for s in b["shapes"]}
        if site==6:
            assert service["arc_id"] in service_ids
            served.add(service["shape_id"])
        assert served==observed,(site,observed-served)
        for b in buses:
            t=b["verification"]
            assert t["body"]["outside_m2"]==t["model"]["outside_m2"]==max(t["tyre_off_m"])==0.
            assert t["steering_deg"]<=45. and t["model"]["clearance_m"]>0.
        count+=len(observed)
        ordinary+=len(buses)
        summary.append(dict(site=site,ordinary_bus_paths=len(buses),shape_ids=sorted(observed),
                 minimum_hull_clearance_m=min((q["verification"]["model"]["clearance_m"]for q in buses),default=None),
                 max_steering_deg=max((q["verification"]["steering_deg"] for q in buses),default=None),
                 service_count=len(service_ids),sedan_fit=sum(t["status"]=="certified" for t in sedans),
                 sedan_total=len(sedans)))
    replay_file=root/f"logs/route-crosscheck-replay-{label}.json"
    if residuals:
        ledger=json.loads(replay_file.read_bytes())
        checked={(q["site"],str(q["arc_id"])):q for q in ledger["checks"]}
        assert set(checked)=={(q["site"],q["id"]) for q in residuals}
        for row in residuals:
            site=row["site"]
            case=checked[site,row["id"]]
            folder=root/"check"/label/f"place_{site:02}"
            assert case["street_sha256"]==sha(folder/"street.glb")
            assert case["contract_sha256"]==sha(folder/"contract.json")
            assert case["CatalogueSedan"]["status"]=="unresolved"
            assert row["movement"]=="UTurn"
            alternative=case["CatalogueSedan"]["alternative_receiving_lane"]
            row.update(catalogue_sedan="unresolved",source_legal=True,
                configured_sedan_clearance_m=case["replay"]["Sedan"]["clearance_m"],
                hatchback_clearance_m=case["replay"]["Hatchback"]["clearance_m"],
                same_approach_alternative_arc_id=alternative["arc_id"] if alternative else None)
    bus=file(f"route-crosscheck-playback-centerLock-{label}-03.json")
    assert bus["street_sha256"]==hashlib.sha256((root/"check"/label/"place_03/street.glb").read_bytes()).hexdigest()
    assert len(bus["poses"])==435
    assert max(max(q["tread_gap_m"].values())for q in bus["poses"])<=.012
    output=dict(label=label,scope="120 m",sedan_fit=motion,unresolved=residuals,bus_summary=summary,
                matched_gtfs_shape_site_pairs=count,directed_bus_candidates=ordinary,service_only_paths=1,
                service_loop=service,station_03=dict(poses=len(bus["poses"]),min_body_m=bus["body"]["body"]["clearance_m"],
                   min_vertical_m=bus["minimum_vertical_clearance_m"],peak_steering_deg=bus["peak_steering_deg"]))
    if residuals:
        trace=compact_reversals(label,residuals)
        output["turn_replay"]=dict(path=str(replay_file.relative_to(root)),sha256=sha(replay_file),
            vehicle_specs=ledger["vehicle_specs"],scope="forward sweeps on the original lane pairs",
            catalogue_sedan_fit=sum(r["sedan_fit"] for r in summary),
            configured_sedan_geometry_only=sum(r["sedan_fit"] for r in summary)+len(residuals),
            compact_trace=str(trace.relative_to(root)),compact_trace_sha256=sha(trace),
            control_checked_hatch_only=len(residuals),
            distinction="The alternate sedan is pavement geometry only. For the remaining turns, the compact replay includes stop lines, signals, tyres and mirrors. It does not enable automatic driving.",
            total=sum(r["sedan_total"] for r in summary))
    measured=root/f"logs/route-crosscheck-measured-{label}-03.verified.json"
    if measured.exists():
        record=json.loads(measured.read_bytes())
        folder=root/"check"/label/"place_03"
        assert record["street_sha256"]==sha(folder/"street.glb")
        assert record["contract_sha256"]==sha(folder/"contract.json")
        checks=record["results"]
        assert all(q["clearance_m"]>0. and max(q["tyre_off_m"])==0. for q in checks)
        output["measured_import"]=dict(path=str(measured.relative_to(root)),sha256=sha(measured),
             profile=record["profile"],mode="opt-in",restored_nonreversals=len(checks),
             clearance_min_m=min(q["clearance_m"] for q in checks),
             excluded_reversals=[q["id"]for q in residuals],
             limitation="Legal arcs remain in the source. The controller refuses the tested reversals and larger bodies on the measured fallback.")
    target=root/f"logs/route-crosscheck-final-{label}.json"
    target.write_text(json.dumps(output,indent=2)+"\n")
    print(target.name,ordinary,"and one service-only bus path",count,"local shape/site pairs",Counter(s["cause"]for s in residuals))


if __name__=="__main__":proof(sys.argv[1])

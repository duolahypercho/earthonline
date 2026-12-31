"""Check final public steps, all landings and actual shared center posts in an exported patch."""
import argparse,json
import numpy as np
import shapely as sp
from merge_rails import exported_floor,flight_checks,source_ways,ROOT,read,fingerprint,missing_stub

def landing_routes(folder, floor, source):
    """Resolve each landing approach from its pinned OSM ways, not its former row number."""
    receipt = source["info"]["walk_source"]
    recipe = ROOT / "logs" / receipt["recipe"]
    if fingerprint(recipe) != receipt["sha256"]:
        raise ValueError(f"Changed stair recipe: {recipe}")
    evidence = json.loads(recipe.read_bytes())["evidence"]
    routes = evidence["routes"]
    approved = evidence["rail_merge"]["route_checks"]
    if not routes or routes.keys() != approved.keys():
        raise ValueError("Incomplete landing approach evidence")
    origin = np.asarray(read(folder, "metadata")["origin_game_xyz"])[::2]
    network = read(folder, "network")["corridors"]
    layout = read(folder, "layout")["trimmed_corridors"]
    sections = read(folder, "sections")
    result = {}
    for key, route in routes.items():
        ways = route["way"]
        matches = [i for i, corridor in enumerate(network)
                   if corridor["highway"] == "footway" and corridor["source_way_ids"] == ways]
        if len(matches) != 1:
            raise ValueError(f"Expected one footway for {ways}, found {len(matches)}")
        i = matches[0]
        row, section = layout[i], sections[i]
        if not (network[i]["id"] == row["corridor_id"] == section["corridor_id"]):
            raise ValueError(f"Mismatched corridor, layout or section for {ways}")
        line = sp.LineString((np.asarray(row["centerline"]) - origin) * [1, -1])
        s = np.arange(.025, line.length, .05)
        if len(s) < 2:
            raise ValueError(f"Too few landing stations for {ways}")

        def at(x):
            return sp.get_coordinates(sp.line_interpolate_point(line, np.clip(x, 0., line.length)))

        heading = at(s + .04) - at(s - .04)
        length = np.linalg.norm(heading, axis=1)
        left, right = [section["carriage_" + k + "_m"] * row[k + "_scale"] * .79
                       for k in ("left", "right")]
        if not np.isfinite(length).all() or np.any(length <= 0) or not (left + right > 0):
            raise ValueError(f"Invalid landing section for {ways}")
        side = np.column_stack([-heading[:, 1], heading[:, 0]]) / length[:, None]
        center = at(s)
        xy = np.stack([center + left * side, center, center - right * side], axis=1)
        z = floor.height(xy.reshape(-1, 2), .00015).reshape(-1, 3)
        supported = np.isfinite(z).all(axis=1)
        baseline = approved[key]
        # A few probes at the outer edge of a trimmed approach may sit outside
        # the walk. Keep the center continuous and require the approved coverage.
        if (not np.isfinite(z[:, 1]).all() or not supported.any()
                or supported.sum() < baseline["supported"] or len(s) != baseline["samples"]):
            raise ValueError(f"Landing support for {ways}: {supported.sum()}/{len(s)} full sections, "
                             f"{np.isfinite(z[:, 1]).sum()} centers")
        cross = 100. * (z[supported, 0] - z[supported, 2]) / (left + right)
        run = np.diff(z[:, 1]) * 100. / .05
        if not np.isfinite(cross).all() or not np.isfinite(run).all():
            raise ValueError(f"Non-finite landing measurements for {ways}")
        result[i] = dict(samples=len(s), supported=int(supported.sum()), center_support=len(s),
                         peak_crossfall_pct=float(np.max(abs(cross))),
                         peak_running_pct=float(np.max(abs(run))), source_way_ids=ways)
    if len(result) != len(routes):
        raise ValueError("Duplicate landing approaches")
    return result


def verify(folder,records,output_dir=None):
    src=records/(folder.name+".frontage.json")
    stamp=read(folder,"record_hashes")
    assert stamp[src.name]==fingerprint(src)
    base=read(folder,"frontage")
    source=json.loads(src.read_bytes())
    flights=[q for q in base["access_flights"] if q["building"].startswith("osm:")]
    assert flights and flights==[q for q in source["access_flights"] if q["building"].startswith("osm:")]
    raw=read(ROOT/"logs","reference_nodes_"+folder.name[-2:])
    manifest=next(q for q in read(ROOT/"records","sources") if q["source"]=="osm/SanFrancisco.osm.gz")
    assert raw["sha256"]==manifest["sha256"]
    refs={q["id"]:q for q in raw["ways"]}
    rules=read(ROOT/"scripts/world-data/sources","california-street-standards")
    standards={k["id"]:k["metricValue"] for k in rules["entries"] if "metricValue" in k}
    floor,risers,metal=exported_floor(folder)
    checks=[]
    for f in flights:
        ways=source_ways(f)
        assert all(refs[k]["tags"]["highway"]=="steps" for k in ways)
        if f.get("shared_center"):assert f["source_ways"]==ways
        check=flight_checks(f,floor,risers,metal,standards)
        offsets=np.array(check["existing_rail_offsets_m"])
        expected=np.array(check["expected_rail_centers_m"])
        assert len(offsets)==len(expected) and np.max(abs(offsets.mean(axis=1)-expected))<.002
        clear=np.diff(offsets.ravel())[1::2]
        assert min(clear)>=standards["sidewalk-throughway-zone-sf"]["alleyOrAdaMin"]
        check["measured_widths_m"]=clear.tolist()
        axis=np.asarray(f["direction"])
        xz=metal[:,:,:2]-np.array(f["origin"])
        t=xz@axis
        u=xz@np.array([-axis[1],axis[0]])
        a=f["edges"][0]-standards["stair-landing-depth"]
        b=f["edges"][-1]+standards["stair-landing-depth"]
        perimeter=(t.min(axis=1)>a-.01)&(t.max(axis=1)<b+.01)&(abs(u).max(axis=1)<f["half_width_m"]+.005)
        posts=perimeter&(np.ptp(metal[:,:,2],axis=1)>.4)
        bases=[]
        for center in expected:
            hit=posts&(abs(u-center).max(axis=1)<.03)
            assert hit.any()
            triangles=metal[hit]
            selected=triangles[np.arange(len(triangles)),np.argmin(triangles[:,:,2],axis=1)]
            level=floor.height(selected[:,:2],.00015)
            embed=level-selected[:,2]
            assert np.isfinite(embed).all() and embed.min()>.025 and embed.max()<.055,(center,embed.min(),embed.max())
            bases.append({"centroid_m":float(center),"seat_samples":len(level),"min_embed_m":float(embed.min()),"max_embed_m":float(embed.max())})
        check["posts"]=bases
        checks.append(check)
        print(ways,"tread samples",check["floor_samples"],"peak mm",round(check["peak_floor_error_mm"],4),"width",np.round(clear,4),"rails",len(bases))
    unresolved=source["info"]["walk_source"]["unresolved"]
    conflicts=[w["way"] for w in source["info"]["walk_source"]["ways"] if not w["raw_direction_agrees"]]
    proof=dict(street_sha256=fingerprint(folder/"street.glb"),source_sha256=fingerprint(src),
            checks=checks,source_direction_conflicts=conflicts,unresolved=unresolved,
            routes=landing_routes(folder,floor,source),stub=missing_stub(folder,floor,refs))
    out=(output_dir or ROOT/"logs")/("public-flights-"+folder.parent.name+"-"+folder.name+".json")
    out.write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
    print("PUBLIC_FLIGHTS_PASS",len(checks),sum(len(c["risers"])for c in checks),sum(c["floor_samples"]for c in checks))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("site")
    a=ap.parse_args()
    verify(ROOT/"check"/a.label/a.site,ROOT/"records"/a.label)

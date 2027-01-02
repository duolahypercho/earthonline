"""Compare native --clip game directories with geometric height enabled and disabled.

From native run python3 -B -m tools.earth_perf.displacement_pair ON/game OFF/game.
Exit 0 for matched projected samples, 1 for incomplete evidence and 2 for invalid data.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct

from . import light_receipts as clips
from .light_receipts import count, finite, flag, require
from .sun_reuse import clip_command, clip_plan

if __package__.startswith("tools."):
    from ..critic import nanite_play
else:
    from critic import nanite_play

PREFIX = "startup: cluster displacement sources "
SWITCH = "nanite-displacement"
REQUIRED = ("cluster-view", "virtual-geometry", "shared-geometry", "nanite-pages", "nanite-lod",
            "nanite-city", "material-parallax", "uv0-maps", "park-aaa-assets")
COUNTS = ("tagged_assets", "diced_assets", "placed", "triangles", "clustered",
          "adaptive_charts", "adaptive_patches", "projected_charts", "projected_missing")
SCOPE = ("Pre-depth camera samples and static source correspondence only. Upload describes the "
         "array allocation. This does not measure parallax execution, final pixel ownership, "
         "silhouettes, screen cracks, ray hits or shadow hits.")


def plan(folder, active):
    specs, vsm, (commit, args, settings) = clip_plan(folder)
    require(vsm and all(flag(args, k) for k in REQUIRED), "missing paired camera controls")
    require(all(args.count("--" + k) + args.count("--no-" + k) <= 1
                for k in (*REQUIRED, SWITCH)), "ambiguous displacement controls")
    require((flag(args, SWITCH) is not False) == active, "wrong displacement side")
    common = [s for s in args if s not in ("--" + SWITCH, "--no-" + SWITCH)]
    return specs, vsm, commit, common, settings


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def sources(folder, active, gaps):
    path = folder / "result.log"
    nanite_play.check_log(path, editor=False)
    with path.open(errors="replace") as lines:
        found = [json.loads(line[len(PREFIX):]) for line in lines if line.startswith(PREFIX)]
    require(len(found) <= 1, "ambiguous startup source records")
    if not found:
        gaps.add(("active" if active else "control") + " missing projected source records")
        return None, {}
    data, = found
    objects = data.pop("objects")
    require(data["projection"] == "world_xz" and count(data["scan_layer"])
            and isinstance(data["scan_id"], str) and data["scan_id"] and valid_hash(data["height_sha256"])
            and all(finite(data[k]) and data[k] > 0 for k in ("size_m", "depth_m"))
            and finite(data["planar_y"]) and len(data["height_range"]) == 2
            and all(map(finite, data["height_range"])) and data["height_range"][0] < data["height_range"][1]
            and count(data["recorded_cells"]) and data["recorded_cells"] == len(objects) > 0,
            "incomplete projected scan identity or cells")
    by_key, seen = {}, set()
    for row in objects:
        require(all(count(row[k]) for k in ("object", "material", "source_material", "source_triangles",
                                            "first_index", "index_count", "base_vertex", "border_edges"))
                and row["source_triangles"] > 0 and row["index_count"] > 0 and row["index_count"] % 3 == 0
                and isinstance(row["source_name"], str) and row["source_name"]
                and all(valid_hash(row[k]) for k in ("source_sha256", "source_material_sha256", "selected_sha256")),
                "invalid projected source range or hash")
        key = tuple(row[k] for k in ("source_name", "source_material_sha256", "source_sha256", "source_triangles"))
        require(key not in by_key and row["object"] not in seen, "duplicate projected cell")
        seen.add(row["object"])
        geo = row["geometric_height"]
        require(all(type(row[k]) is bool for k in ("geometric_height", "clustered", "adaptive_candidate"))
                and (active or not geo) and (not row["adaptive_candidate"] or geo and row["clustered"])
                and row["binding_matches"] is True and row["material_layer"] == (-2 if geo else -1)
                and (row["material"] != row["source_material"]) == geo
                and (row["selected_sha256"] != row["source_sha256"]) == geo,
                "wrong projected material or geometry ownership")
        require(row["bounds_cover_source"] is True and clips.xyz(row["min"]) and clips.xyz(row["max"])
                and all(lo <= hi for lo, hi in zip(row["min"], row["max"]))
                and row["border_matches"] is True, "unverified projected bounds or border")
        triangles, scale = row["index_count"] // 3, 1
        while triangles % 4 == 0 and triangles > row["source_triangles"]:
            scale *= 2
            triangles //= 4
        require(triangles == row["source_triangles"] and (scale > 1) == geo, "invalid dicing ratio")
        by_key[key] = dict(row, edge_scale=scale)
    return data, by_key


def pair_sources(on, off, gaps):
    scan, enabled = sources(on, True, gaps)
    reference, disabled = sources(off, False, gaps)
    if not enabled or not disabled:
        return None, {}
    require(scan == reference and enabled.keys() == disabled.keys(), "projected sources differ")
    pairs = {}
    for key, a in enabled.items():
        b = disabled[key]
        require(a["border_edges"] == b["border_edges"] * a["edge_scale"],
                "projected edge count differs from source")
        for bound in ("min", "max"):
            x, y, z = a[bound]
            u, v, w = b[bound]
            require((x, z) == (u, w) and -1e-5 <= v - y <= scan["depth_m"] + 1e-5,
                    "projected bounds differ beyond depth envelope")
        if not a["geometric_height"]:
            gaps.add(f"active object {a['object']} retained its original material")
        pairs[a["object"]] = dict(active=a, control=b)
    return scan, pairs


def feedback(c, active, tick, start, gaps):
    """Only accept current, complete readbacks. A startup candidate alone has no samples."""
    roster = c.get("roster") or {}
    pages = c.get("nanite_pages") or {}
    rt = pages.get("runtime") or {}
    fb = rt.get("feedback") or {}
    d = pages.get("displacement") or {}
    side = "active" if active else "control"
    failures = []
    for name, reason in (("camera", roster.get("camera_fallback")), ("pages", pages.get("fallback")),
                         ("runtime", rt.get("fallback")), ("overflow", rt.get("overflow"))):
        if reason:
            failures.append(f"{name} {reason}")
    if (roster.get("camera") is not True or c.get("shared_geometry") is not True
            or not all(pages.get(k) is True for k in ("requested", "applied", "nanite_lod", "nanite_groups"))):
        failures.append("shared Nanite camera unavailable")
    if fb.get("state") != "measured" or fb.get("source_shading_active") is not True:
        failures.append("feedback " + str(fb.get("state")))
    else:
        serials = [c["submitted_serial"], c["consumed_serial"], fb["submitted_serial"],
                   fb["consumed_serial"], fb["source_serial"]]
        require(all(count(n) and n > tick for n in serials) and len(set(serials)) == 1
                and serials[0] == start + tick, f"{side} stale camera feedback")
        require(count(rt["overflow"]), "missing overflow counter")
    binding = d.get("projected_binding") or {}
    if (binding.get("state") != "uploaded_4k" or not count(binding.get("bytes")) or not binding["bytes"]
            or binding.get("material_parallax") is not True):
        failures.append(f"scan binding {binding.get('state')}, parallax {binding.get('material_parallax')}")
    if d.get("state") != ("adaptive_patches" if active else "disabled"):
        failures.append("displacement " + str(d.get("state")))
    if d.get("projected_missing"):
        failures.append("projected scan missing")
    if d:
        require(all(count(d[k]) for k in COUNTS), "invalid displacement counters")
        if not active:
            require(not any(d[k] for k in COUNTS), "control still contains displaced assets")
        elif d["state"] == "adaptive_patches":
            require(0 < d["adaptive_charts"] <= d["clustered"] <= d["placed"] <= d["triangles"]
                    and d["adaptive_patches"] > 0 and d["projected_charts"] <= d["diced_assets"] <= d["tagged_assets"],
                    "inconsistent adaptive chart counters")
            if not d["projected_charts"]:
                failures.append("no projected chart")
    return patch_readback(rt, roster, c, active, failures, side, gaps)


def patch_readback(rt, roster, c, active, failures, side, gaps):
    rows = rt.get("tessellated_samples_by_scene_row")
    totals = [rt.get(k) for k in ("tessellated_patches", "tessellated_triangles",
                                  "tessellated_visible_samples", "shortened_visible_samples")]
    if not active:
        require(rows in (None, []) and all(n is None or count(n) and n == 0 for n in totals),
                "control still contains patch work")
    elif not rows or any(n is None for n in totals):
        failures.append("no per-material patch readback")
    if failures:
        gaps.update(f"{side} {s}" for s in failures)
        return None
    if not active:
        require(count(roster["static_clusters"]), "missing control cluster span")
        return {r["object"] for r in c.get("visible_samples", [])
                if count(r["id"]) and r["id"] < roster["static_clusters"] and r["level"] != "split"}
    patches, triangles, samples, shortened = totals
    require(all(map(count, totals)) and patches <= triangles <= 4*patches and shortened <= samples
            and (not samples or patches), "inconsistent patch totals")
    table = {}
    for entry in rows:
        require(isinstance(entry, list) and len(entry) == 3 and all(map(count, entry))
                and tuple(entry[:2]) not in table, "invalid or duplicate patch row")
        obj, material, n = entry
        table[obj, material] = n
    require(sum(table.values()) == samples, "patch row sum differs from total")
    return table


def read_clip(folder, spec, commit, vsm, identity, active, gaps):
    doc = json.loads((folder / (spec["name"] + ".json")).read_bytes())
    step = clips.clip_sequence(spec, doc, commit, vsm)
    clip_command(folder, doc, commit, identity)
    require(doc["settle_at_start"]["settled"] is True and doc["day_of_year"] == spec.get(
        "day_of_year", doc["day_of_year"]), "unsettled clip or wrong day")
    signature = [doc.get(k) for k in ("width", "height", "day_of_year", "sky_state_input",
                                      "world_time_s", "sun_clock", "weather")]
    frames, images = [], []
    for n, row in enumerate(doc["frames"]):
        tick = n * step
        key = clips.clip_frame(folder, spec, doc, row, n, tick)
        images.append(key.pop("sha256"))
        signature.append(key)
        c = row.get("cluster_geometry") or {}
        d = (c.get("nanite_pages") or {}).get("displacement")
        if n == 0:
            start, cook = c.get("submitted_serial"), d
        require(cook == d, "displacement cook changed through clip")
        frames.append(feedback(c, active, tick, start, gaps))
    return signature, images, frames, cook


def compare(on, off):
    specs, vsm, commit, args, settings = plan(on, True)
    require((specs, vsm, commit, args, settings) == plan(off, False),
            "different camera plan, revision, flags or settings")
    identity, gaps, results = {}, set(), {}
    scan, pairs = pair_sources(on, off, gaps)
    projected = Counter()
    for spec in specs:
        a, images, active, d = read_clip(on, spec, commit, vsm, identity, True, gaps)
        b, controls, baseline, ref = read_clip(off, spec, commit, vsm, identity, False, gaps)
        require(a == b, "different captured cameras, clocks, weather or lenses")
        if not results:
            cooks = d, ref
        require(cooks == (d, ref), "displacement cook changed across clips")
        if pairs and d and ref:
            diced = [p["active"] for p in pairs.values() if p["active"]["geometric_height"]]
            require(len({row["material"] for row in diced}) == d["projected_charts"]
                    and len(diced) <= d["placed"]
                    and sum(row["index_count"] // 3 for row in diced) <= d["triangles"],
                    "startup projected geometry differs from reported cook")
            if d.get("projected_binding") != ref.get("projected_binding"):
                gaps.add("different active and control scan allocations")
        covered, other = [], 0
        for frame, (table, visible) in enumerate(zip(active, baseline)):
            if table is None or visible is None:
                continue
            for (obj, material), n in table.items():
                if obj not in pairs:
                    other += n
                    continue
                source, control = pairs[obj]["active"], pairs[obj]["control"]
                require(source["adaptive_candidate"] and material == source["material"],
                        "patch feedback differs from projected startup material or candidate")
                if n:
                    projected[obj] += n
                    covered.append(dict(frame=frame, object=obj, material=material, pre_depth_samples=n,
                                        control_static_selection=control["object"] in visible))
        results[spec["name"]] = dict(frames=len(active), other_pre_depth_samples=other, covered=covered,
                                     different_pngs=sum(a != b for a, b in zip(images, controls)))
    if not projected:
        gaps.add("no paired projected samples before ordinary depth")
    return dict(state="incomplete" if gaps else "observed", gaps=sorted(gaps), scope=SCOPE,
                commit=commit, exe_sha256=identity["exe_sha256"], scan=scan,
                active_cook=cooks[0], control_cook=cooks[1], sources=list(pairs.values()),
                projected_pre_depth_samples=dict(projected), clips=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.active, args.control)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(state="invalid", error=str(exc))))
        return 2
    return int(report["state"] != "observed")


if __name__ == "__main__":
    raise SystemExit(main())

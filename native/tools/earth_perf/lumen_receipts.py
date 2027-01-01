"""Read native --light-check, --editor-check and --pt-frames Lumen receipts.

From native: python3 -m tools.earth_perf.lumen_receipts REPORT [--require P-L15]
REPORT is a directory or one of its NAME.json / NAME.lumen.json receipts.
For fixed native path captures use REF --against CONTROL --require P-L21.
A single capture reports receiver weights without a comparison.
Exit 2 for invalid data, 1 for missing required measurements or no functional
measurements. Draw evidence cannot approve tickets, attribute final pixels
or turn a partial editor run into a completed check.
"""
import argparse
import json
import math
from pathlib import Path
import sys


# Never promote survey flags, pass submissions or lifetime stats to hits.
MISSING = {
    "P-L01": "No per-ray software geometry hits",
    "P-L02": "No per-ray terrain hits",
    "P-L03": "No distant-hit handoff counts",
    "P-L04": "Needs physical adapter validation",
    "P-L05": "No strand transmittance samples",
    "P-L14": "No paired world-cache hit readback",
    "P-L16": "Probe submission does not measure the filter",
    "P-L17": "No translucency volume samples",
    "P-L18": "Depth support does not measure layered scattering",
    "P-L19": "Reflection resolve does not measure denoising",
    "P-L20": "Coverage maps are diagnostic support",
    "P-L21": "No converged reference comparison",
}
TASKS = [f"P-L{i:02}" for i in range(1, 22)]
PASSES = ("screen_probes probe_visibility screen_trace_gi screen_trace_reflections "
          "surface_cache radiosity radiance_cache reflections rt_reflection_trace "
          "rt_glass_trace rt_sun_shadow_trace").split()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def count(x):
    return type(x) is int and x >= 0


def counts(row, fields):
    values = [row[k] for k in fields.split()]
    check(all(map(count, values)), f"Bad counts for {fields}")
    return values


def evidence(active, scope, counters, fallback=False):
    state = "measured" if active else "fallback" if fallback else "unmeasured"
    return dict(state=state, scope=scope, counters=counters)


def submissions(s, frame, regional):
    check(count(s["shot_frame"]) and s["shot_frame"] == frame and s["same_view"] is True
          and type(regional) is bool and s["regional"] is regional, "Wrong draw or view")
    live = all(s[k] is True for k in ("trace_scene_attached", "trace_camera_supported", "trace_scene_live"))
    passes = s["passes"]
    for name in PASSES:
        p = passes[name]
        before, after, delta = p["before"], p["after"], p["delta"]
        check(all(v is None or count(v) for v in (before, after, delta))
              and type(p["requested"]) is bool and type(p["pipeline_attached"]) is bool,
              f"Invalid {name} clock")
        if p["status"] == "submitted":
            check(live and p["requested"] and p["pipeline_attached"] and delta == 1
                  and count(before) and after == before + 1, f"Unpaired {name} submission")
        else:
            check(p["status"] in ("disabled", "missing_resource", "unavailable", "view_ineligible",
                                  "scene_not_live", "not_submitted", "missing_counter")
                  and before == after and delta == (None if before is None else 0),
                  f"Unexpected {name} submission")
    return {k: passes[k]["status"] for k in PASSES}


def contact(c, gather):
    if c is None:
        return evidence(False, "No measured GI contact receivers", None)
    check(c["schema"] == "eo-gi-contact/1", "Unknown contact schema")
    total, refused, ineligible, clear, covered, corrected, bent, dark, bounce = counts(
        c, "receivers stencil_fallback ineligible clear already_covered corrected bent darkened bounce_fallback")
    check(total > 0 and total == refused + ineligible + clear + covered + corrected
          and max(bent, dark, bounce) <= corrected, "GI contact receivers do not balance")
    hits, fallback = counts(gather, "restir_receivers restir_fallback")
    check(not (hits + fallback) or (fallback == refused and hits + fallback == total),
          "ReSTIR and GI contact disagree")
    for k, limit in (("mean_residual", 1), ("mean_bend_deg", 180), ("mean_relative_luma_loss", 1)):
        check((number(c[k]) and 0 <= c[k] <= limit) if corrected else c[k] is None,
              f"Bad GI contact {k}")
    pair = c["bent_sample"]
    if bent:
        check(isinstance(pair, dict) and len(pair["pixel"]) == 2 and all(map(count, pair["pixel"])),
              "Missing contact pixel")
        for k in ("normal", "bent_normal"):
            n = pair[k]
            check(len(n) == 3 and all(map(number, n)) and abs(math.hypot(*n) - 1) < .02,
                  "Invalid packed contact normal")
        check(all(number(pair[k]) and 0 <= pair[k] <= 1 for k in ("residual", "relative_luma_loss")),
              "Invalid contact sample")
    else:
        check(pair is None, "Stale contact pair")
    return evidence(bent and dark and c["mean_residual"] and c["mean_bend_deg"] and c["mean_relative_luma_loss"],
                    "Correction before filtering. One bent normal pair, no matched corner comparison",
                    c, refused or bounce)


def refinement(r):
    if r is None:
        return evidence(False, "Directional cache not measured", None), 0
    rays, attempted, accepted, updates = counts(r, "rays attempted accepted matched_cards")
    t, w = r["refinement"], r["weights"]
    reasons = "unsupported near unavailable projection visibility_class blocked outside stale_motion moving_owner"
    check(rays % 64 == 0 and sum(counts(t, "retained moving depth_or_backface new_or_disabled")) == rays
          and t["active"] is (t["retained"] > 0)
          and accepted + sum(counts(r["reject"], reasons)) == attempted
          and updates <= rays and sum(counts(w, "full partial")) == accepted,
          "Unbalanced directional cache")
    for k in ("cache_sum", "cache_y", "hardware_residual_y", "hardware_before_y"):
        lo, hi = w["q16_low_high"][k]
        check(count(lo) and count(hi) and max(lo, hi) < 2**32 and number(w[k])
              and w[k] == ((hi << 32) | lo) / 65536, "Bad directional sum")
    check(w["full"] <= w["cache_sum"] <= accepted and counts(w, "out_of_range") == [0],
          "Unusable directional weights")
    return evidence(t["retained"] and accepted and w["cache_sum"] and w["cache_y"],
                    "Directions retained and positive gather energy before clipping, no per-tap lineage",
                    r, attempted > accepted), updates


def probe_filter(c, probes):
    if c is None:
        return evidence(False, MISSING["P-L16"], None)
    cells, shared, taps, changed = counts(c, "cells shared positive_taps radiance_changed")
    check(cells >= shared >= changed and shared <= taps <= 8 * shared
          and (probes or not cells), "Invalid spatial filter or stale probe pass")
    return evidence(changed, "Spatial neighbours changed half-float RGB before gather. "
                    "Guidance and child placement require separate observations.", c, cells)


def groom(c, probes, screen_trace):
    if c is None:
        return evidence(False, MISSING["P-L05"], None)
    queries = changed = attenuated = 0
    for name in ("screen", "traced"):
        lane = c[name]
        q, a, delta = counts(lane, "queries attenuated radiance_changed")
        check(not q or name != "screen" or screen_trace, "Screen hair without a screen trace")
        loss = lane["max_loss"]
        check(q >= a >= delta and (probes or not q), f"Unpaired groom rays in {name}")
        # A positive, sub-quantum loss can round to zero. No rays means no maximum.
        check((loss is None if not q else number(loss) and 0 <= loss <= 55050 / 65535
               and (a > 0 or loss == 0)), f"Invalid groom transmission in {name}")
        queries += q
        attenuated += a
        changed += delta
    result = evidence(changed, "Incoming probe RGB before filtering and composition", c, queries)
    if attenuated and not changed:
        result["state"] = "partial"
    return result


def far_field(c, directional, passes, regional):
    if c is None:
        return evidence(False, MISSING["P-L03"], None)
    check(c["schema"] == "eo-far-field/1", "Unknown far-field schema")
    changed = []
    queries = 0
    for lane in ("diffuse_probes", "reflections"):
        rays, misses, hits, used, delta = counts(c[lane], "queries misses triangle_hits used changed")
        check(rays == misses + hits and hits >= used >= delta and not (rays and regional),
              f"Inconsistent far-field {lane}")
        if rays:
            if lane == "diffuse_probes":
                check(directional is not None and rays <= counts(directional, "misses")[0],
                      "Far queries exceed native probe misses")
            else:
                check(passes["rt_reflection_trace"] == "submitted", "Stale far reflection")
        queries += rays
        changed.append(delta)
    result = evidence(all(changed), "Requires changed incoming RGB in both lanes before subsequent shading", c, queries)
    if any(changed) and not all(changed):
        result["state"] = "partial"
    return result


def cards(out, sample, cache, draw, c, radio, directional, gather):
    tasks = out["tasks"]
    passes = out["submissions"]
    pages, side, gen, clock = counts(cache, "cards side_texels generation frames")
    check(pages > 0 and side == 16 and all(cache[k] is True for k in ("bound", "observed", "ready"))
          and passes["surface_cache"] == "submitted" and draw["passes"]["surface_cache"]["after"] == clock
          and cache["lifecycle"]["awaiting_sync"] is False, "Stale or unobserved card atlas")
    valid, invalid, outside, hits, lookups, missed = counts(
        c, "valid_texels invalid_texels outside_depth matched lookups fallback")
    check(valid + invalid + outside == pages * side**2 and hits + missed == lookups
          and missed == sum(counts(c, "unsupported unregistered outside_bounds no_coverage")),
          "Unbalanced card coverage")
    v, m = c["visibility"], c["multiview"]
    reuse, traced, moving, overlap = counts(v, "reused_texels retraced_texels moving_queries moving_overlaps")
    covered, raster, confirmed, fallback = counts(m, "covered_texels raster_hits confirmed_hits ray_fallbacks")
    visibility = cache["lifecycle"]["visibility"]
    check(reuse + traced + raster == pages * side**2 and overlap <= moving
          and covered == raster + confirmed + fallback
          and (not covered or cache["multiview"]["active"] is True)
          and (not reuse or visibility["active"] is True), "Unbalanced visibility")
    tasks["P-L06"] = evidence(reuse, "Reused static intersections, lighting refreshed",
                              dict(visibility=v, lifecycle=visibility), traced)
    tasks["P-L07"] = evidence(raster or confirmed, "Confirmed hits also used a ray",
                              dict(multiview=m, source=cache["multiview"]), fallback)
    classes = c["coverage_by_class"]
    rows = []
    for name in ("static", "rigid", "skinned", "leaf", "posed_person", "other"):
        row = counts(classes[name], "captured_texels lookups matched fallback")
        check(row[1] == row[2] + row[3], f"Bad {name} attribution")
        rows.append(row)
    check(list(map(sum, zip(*rows))) == [valid, lookups, hits, missed], "Card class totals disagree")
    registration = cache["registration_by_class"]
    for kind in ("static", "rigid", "skinned"):
        submitted, admitted, rejected = counts(registration[kind], "submitted admitted fallback")
        check(submitted == admitted + rejected and (not classes[kind]["matched"] or admitted),
              f"Invalid {kind} card registration")
    tasks["P-L08"] = evidence(hits, "All card matches by class, including updater hits",
                              dict(registration=registration, coverage=classes), missed)
    tiles = c["direct_lighting"]
    binned, other, shared, point, prepared, stale = counts(
        tiles, "binned_tiles unbinned_tiles shared_word_reads point_word_reads prepared_words stale_words")
    check(not stale and binned + other == pages*4 and prepared <= binned*32
          and (not shared or prepared), "Stale or invalid tile words")
    tasks["P-L09"] = evidence(shared, "Consumed shared tile words", tiles, point)
    check((radio is not None) == (passes["radiosity"] == "submitted")
          and (directional is not None) == (passes["radiance_cache"] == "submitted"),
          "Cache counter and submission disagreement")
    tasks["P-L10"] = evidence(False, passes["radiosity"], None)
    if radio is not None:
        t = radio["temporal"]
        rays, integrated = counts(radio, "rays integrated")
        check(integrated <= valid and sum(counts(radio, "cache_hits sky_misses uncached_hits")) == rays
              and sum(counts(t, "retained new_or_dynamic capture_changed ray_changed")) * 16 == rays
              and t["active"] is (t["retained"] > 0), "Radiosity decisions disagree")
        tasks["P-L10"] = evidence(integrated and t["retained"], "Integrated texels and retained probes", radio)
    lite, lf, restir, rf = counts(gather, "lite_receivers lite_fallback restir_receivers restir_fallback")
    probes = passes["screen_probes"] == "submitted"
    check(not (lite + lf and (probes or restir + rf))
          and (probes or not (restir + rf or c.get("gi_contact"))), "Incompatible gather owners")
    tasks["P-L11"] = evidence(lite, "Lite field receivers", dict(receivers=lite, fallback=lf), lf)
    tasks["P-L12"] = evidence(restir, "Supported ReSTIR stencils", dict(receivers=restir, fallback=rf), rf)
    tasks["P-L13"], updates = refinement(directional)
    tasks["P-L03"] = far_field(c.get("far_field"), directional, passes, sample["regional"])
    tasks["P-L05"] = groom(c.get("groom"), probes, passes["screen_trace_gi"] == "submitted")
    tasks["P-L16"] = probe_filter(c.get("probe_filter"), probes)
    tasks["P-L15"] = contact(c.get("gi_contact"), gather)
    gi, = counts(sample, "gi_card_matches")
    check(gi + updates == hits, "GI card matches include updater hits")
    out["cards"] = dict(generation=gen, pages=pages, captured_texels=valid, lookups=lookups,
                        matched=hits, updater_matches=updates, gi_gather_matches=gi, fallback=missed)


def empty(reason, fallback=False):
    return {k: evidence(False, MISSING.get(k, reason), None, fallback and k not in MISSING)
            for k in TASKS}


def light(shot, spec, entry, frames):
    taa = shot["taa"]
    name, frame = shot["name"], entry["frame"]
    check(spec == shot["input"] and name == spec["name"] == entry["name"]
          and count(frame) and frame == taa["scene_light"]["frames_noted"] >= frames
          and taa["frames"] == taa["fixed_frames"] == frames, "Wrong light-check frame or pose")
    s = taa.get("lumen_evidence")
    out = dict(name=name, scene_frame=frame, state="unmeasured", tasks=empty("No Lumen evidence"))
    if s is None:
        return out
    # This is a pose-local draw index. The saved linear scene clock can span multiple poses.
    state, draw = s["status"], s["draw_submissions"]
    check(count(s["shot_frame"]) and s["shot_frame"] == frames, "Wrong saved draw")
    out.update(frame=frames, state=state, submissions=submissions(draw, frames, s["regional"]))
    if state != "recorded":
        check(state in ("no_surface_cache_or_gi", "gi_not_traced", "no_card_capture")
              and not any(k in s for k in ("surface_cache", "receivers", "gi_card_matches")),
              "Invalid Lumen fallback")
        out["tasks"] = empty(state, True)
        return out
    cache, support = s["surface_cache"], s["receivers"]
    cards(out, s, cache, draw, cache["counters"], cache["radiosity"]["counts"],
          cache["radiance_cache"], cache["final_gather"])
    check(support["shot_frame"] == frames and support["card_generation"] == cache["generation"]
          and support["awaiting_sync"] is False and support["page_activity"] == cache["lifecycle"]["visibility"]
          and counts(s, "gi_trace")[0] > 0 and support["trace_submissions"]["ray_gi"] == s["gi_trace"],
          "Stale receiver map")
    depths = {}
    for key in ("gi", "reflections", "thin_sheet_front"):
        grid = support[key]
        if grid is not None:
            width, height = grid["size"]
            check(count(width) and count(height) and width * height > 0
                  and sum(counts(grid, "valid no_result")) == width * height,
                  f"Bad receiver depth for {key}")
            depths[key] = dict(size=grid["size"], valid=grid["valid"], no_result=grid["no_result"])
    check("reflections" not in depths or out["submissions"]["rt_reflection_trace"] == "submitted",
          "Stale reflection depth")
    out["depth_support"] = depths
    out["regional"] = s["regional"]
    return out


def editor(d):
    revision, shown = d["revision"], d["presented_frame"]
    s = d["sample"]
    host, _, seq = revision.rpartition("-")
    check(host and seq.isdecimal() and count(shown) and shown > 0 and counts(s, "revision") == [int(seq)],
          "Stale editor counter revision")
    pair = d["renderer"]
    for role in ("earth_status", "earth_features"):
        row = pair[role]
        check(row["revision"] == row["presented_revision"] == revision and row["same_frame"] is True
              and row["presented_frame"] == shown, f"Unpaired {role} survey")
    check(pair["earth_features"]["rendering"]["activation"]["revision"] == revision,
          "Stale feature survey")
    renderer = pair["earth_status"]["rendering"]
    last = renderer.get("lumen_observation")
    if last:
        check(counts(last, "revision") == [int(seq)], "Stale survey observation")
    state = s["state"]
    out = dict(revision=revision, survey_frame=shown, camera_at_survey=d["camera"], state=state)
    gpu, lumen = renderer.get("gpu_passes", {}), renderer.get("lumen", {})
    # These can be newer than the GPU readback. They are context only.
    out["survey_only"] = {key: src[key] for src, keys in (
        (gpu, ("software_vehicles", "terrain_visibility", "lumen_hair")),
        (lumen, ("world_cache", "probe_sampling", "reference", "gi_contact", "final_gather")))
        for key in keys if key in src}
    if state != "recorded":
        check(state in ("waiting", "residency", "unavailable")
              and isinstance(s["reason"], str) and s["reason"].strip()
              and not any(k in s for k in ("counters", "submissions", "gi_card_matches")),
              "Unexplained or mixed editor fallback")
        out.update(reason=s["reason"], tasks=empty(s["reason"], state == "unavailable"))
        if state == "residency" and isinstance(s.get("cards"), dict):
            out["resident_pages"] = s["cards"].get("cards")
        return out
    frame, = counts(s, "frame")
    check(0 < frame <= shown and last and last["state"] == "recorded"
          and frame <= counts(last, "frame")[0] <= shown
          and (frame != last["frame"] or s == last), "Editor sample disagrees with its survey")
    check(gpu.get("rt_gi") is True and gpu.get("lumen_surface_cache") is True,
          "Ineligible editor trace")
    draw = s["submissions"]
    out.update(frame=frame, regional=s["regional"], submissions=submissions(draw, frame, s["regional"]),
               tasks=empty(""))
    cards(out, s, s["cards"], draw, s["counters"], s["radiosity"], s["radiance"], s["final_gather"])
    return out


def read(path):
    return json.loads(path.read_bytes())


def verify(path, against=None):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    info = read(folder / "inputs.json")
    if "path_trace" in info:
        from .lumen_reference import compare
        report = compare(path, against)
        for row in report["observations"]:
            row["tasks"] = empty("No GI survey in a fixed native path comparison")
            row["tasks"]["P-L21"] = evidence(
                row["state"] == "measured", row["reason"], row["shot"]["history"],
                row["state"] == "fallback")
        return report
    check(against is None, "--against needs a fixed path-tracer report")
    if info.get("editor_check") is True:
        files = sorted(folder.glob("*.lumen.json")) if path == folder else [path]
        check(files and all(p.name.endswith(".lumen.json") for p in files), "Missing named editor observations")
        commit, = info["commits"].values()
        check(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Missing editor commit")
        poses = [dict(name=p.name.removesuffix(".lumen.json"), **editor(read(p))) for p in files]
        revisions = [p["revision"] for p in poses]
        check(len(set(revisions)) == len(poses) and len({r.rsplit("-", 1)[0] for r in revisions}) == 1,
              "Reused editor revision or mixed sessions")
        return dict(mode="editor", commit=commit, observations=poses)
    # Reuse the frozen camera, shot names, release identity and fixed-frame
    # contract. This report is independent of the DI and image verifier.
    from .light_receipts import FRAMES, plan
    run = plan(folder)
    poses = []
    for spec, entry in zip(run["poses"], run["checks"]):
        name = spec["name"]
        shot = folder / (name + ".json")
        if path != folder and path != shot:
            continue
        data = read(shot)
        check(data["file"] == data["taa"]["scene_light"]["png"] == name + ".png"
              and read(folder / (name + ".scene.json")) == data["taa"]["scene_light"],
              "Wrong light-check sidecar")
        poses.append(light(data, spec, entry, FRAMES))
    check(poses, "Undeclared light-check pose")
    return dict(mode="light", commit=run["commit"], observations=poses)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path, help="Matched real-time path control without --pt-reference")
    parser.add_argument("--require", choices=TASKS, action="append", default=[],
                        help="Require this functional counter on every selected draw (repeatable)")
    args = parser.parse_args(argv)
    try:
        report = verify(args.report, args.against)
        for pose in report["observations"]:
            pose["measured"] = [k for k, v in pose["tasks"].items() if v["state"] == "measured"]
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(any(not p["measured"] or set(args.require) - set(p["measured"])
                       for p in report["observations"]))
    except (OSError, EOFError, ValueError, KeyError, TypeError, OverflowError, AttributeError, IndexError, ImportError) as exc:
        print(f"Invalid Lumen receipt: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

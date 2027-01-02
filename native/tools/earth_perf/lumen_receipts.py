"""Read native --light-check, --editor-check, --region-crossing and --pt-frames Lumen receipts.

From native run python3 -m tools.earth_perf.lumen_receipts REPORT
REPORT is a directory or one of its NAME.json / NAME.lumen.json receipts.
For paired contact pixels use CONTACT_CLIPS --against DISABLED_CLIPS --require P-L15.
For multiview cards use CARD_MASKS --against CARD_FIRST --require P-L07.
For shared lights use CARD_MASKS --against CARD_DIRECT --require P-L09.
This compares sampled RGB and mask reads. Moving and offscreen emitters need separate evidence.
For Lite use LITE_FIELD --against BASE_FIELD --require P-L11.
For probes use ADAPTIVE --against FIXED --probe-arms SPATIAL GUIDED --require P-L16.
For ReSTIR use GATHER --against SCREEN_PROBES --require P-L12.
For native field refinement use FIELD --against LEGACY_CACHE --require P-L13.
For fixed native path captures use REF --against CONTROL --require P-L21.
Add --earlier LOW MID to compare three increasing reference accumulations.
For P-L21 acceptance add --require-convergence for shrinking matched changes.
Without it P-L21 denotes only a measured reference and real-time comparison.
For matched surface registration use CARDS --against DIRECT --require P-L08.
For two closed panes use GLASS --against NO_REPROJECTION --require P-L18.
For reflection history use FILTERED --against NATIVE --require P-L19.
Single reports retain the ordered-depth survey, including earlier releases.
For the page lifecycle across edits, motion or regional cuts use
python3 -m tools.earth_perf.card_receipts CARDS --against DIRECT.
P-L08 requires a GI gather match and a GI fallback for each required class
across the selected still poses. Aggregate-only archives cannot distinguish
updater hits.
A single capture reports receiver weights without a comparison.
Exit 2 for invalid data, 1 for missing required measurements or no functional
measurements. Draw evidence cannot approve tickets, attribute final pixels
or turn a partial editor run into a completed check.
"""
import argparse
import json
import math
from pathlib import Path
import struct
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
GATHER = "lumen-restir-gather"
FIELD = "lumen-radiance-cache"
PAIRED_GI = {GATHER: "P-L12", FIELD: "P-L13"}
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


def corner_contact(c):
    """A bent normal alone can come from one edge. Require two distinct blockers."""
    corners = c["corners"]
    check(isinstance(corners, dict) and corners.get("schema") == "eo-gi-contact-corners/1",
          "Unknown GI corner schema")
    corrected, bent, covered, dark = counts(corners, "corrected bent already_covered bent_and_darkened")
    check(dark <= bent <= corrected <= c["corrected"] and dark <= c["darkened"]
          and bent <= c["bent"] and covered <= c["already_covered"], "Unbalanced GI corner decisions")
    sample = corners["sample"]
    if not dark:
        check(sample is None, "Stale GI corner pair")
        return False
    check(isinstance(sample, dict) and len(sample["pixel"]) == 2
          and all(count(x) and x < 65536 for x in sample["pixel"]), "Missing GI corner pixel")
    n, direction = sample["normal"], sample["bent_normal"]
    faces = sample["blocker_normals"]
    check(len(faces) == 2 and all(len(v) == 3 and all(map(number, v)) and abs(math.hypot(*v) - 1) <= .01
                                for v in (n, direction, *faces)), "Invalid GI corner normals")

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    a, b = faces
    # Match the packed normal tolerance used by the renderer. The scalar
    # triple product rejects a pair of apparent walls in the same plane.
    volume = sum(n[i]*(a[i-2]*b[i-1] - a[i-1]*b[i-2]) for i in range(3))
    check(n != direction and dot(n, direction) >= -.02 and abs(volume) >= .47
          and max(abs(dot(n, a)), abs(dot(n, b)), abs(dot(a, b))) <= .52,
          "Invalid GI corner geometry")
    before, after = sample["before_luma"], sample["after_luma"]
    loss, residual = sample["relative_luma_loss"], sample["residual"]
    check(all(map(number, (before, after, loss, residual))) and before > after >= 0
          and 0 < residual <= 1 and 0 < loss <= 1
          and abs((before-after) / max(before, 1e-8) - loss) < 2/65535,
          "Invalid GI corner irradiance pair")
    return True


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
    corner = "corners" in c and corner_contact(c)
    scope = ("One corner with two blocker normals and paired irradiance before filtering"
             if corner else "Correction before filtering. One bent normal pair, no matched corner comparison")
    return evidence(bent and dark and c["mean_residual"] and c["mean_bend_deg"] and c["mean_relative_luma_loss"],
                    scope, c, refused or bounce)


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


def probe_sampling(data, draw=None, previous=None, requested=None):
    """Separate current child counts from late readbacks and unstamped archives."""
    if data is None:
        data = {}
    check(isinstance(data, dict), "Invalid probe sampling record")
    sample = data.get("placements")
    check(sample is None or isinstance(sample, dict), "Invalid adaptive placements")
    source = sample.get("gi_frame") if sample is not None else None

    def report(state):
        return dict(data, placements=sample if state == "current" else None,
                    placement_provenance=dict(state=state, source_gi_frame=source))

    if "gi_frame" not in data:
        check(sample is None or "gi_frame" not in sample, "Placement without a GI clock")
        return report("unknown")
    frame = data["gi_frame"]
    route = data["adaptive"]
    active = route["active"]
    check(type(active) is bool and type(route["requested"]) is bool
          and (requested is None or route["requested"] is requested)
          and (not active or route["requested"]), "Invalid adaptive request")
    check(frame is None or (count(frame) and frame > 0), "Invalid GI clock")
    if draw is not None and frame is not None:
        # GI counts every encode attempt. gi_trace counts successful traces.
        # A skipped startup draw can leave an offset between the two clocks.
        check(draw["submissions"]["screen_probes"] == "submitted" and frame >= draw["gi_trace"],
              "Unsubmitted probe GI clock")
        prior = (previous or {}).get("probes", {}).get("gi_frame")
        if prior is not None:
            check(0 < draw["gi_trace"] - previous["gi_trace"] <= frame - prior
                  <= draw["frame"] - previous["frame"], "Inconsistent probe GI clock")
    if not active:
        check(sample is None, "Inactive adaptive placements")
        return report("inactive")
    check(frame is not None and data["filter"]["active"] is False and counts(data, "filter_mode") == [0],
          "Invalid adaptive atlas")
    if draw is not None:
        # The adaptive gather reads the raw atlas. It precludes the spatial
        # filter and the GI contact correction that depends on that filter.
        filtered = draw["tasks"]["P-L16"]["counters"]
        check(draw["owner"] == "screen probes" and draw["submissions"]["probe_visibility"] == "submitted"
              and not (filtered and filtered["cells"]) and draw["tasks"]["P-L15"]["counters"] is None,
              "Wrong adaptive gather owner")
    if sample is None:
        return report("pending")
    refused, children = counts(sample, "refused children")
    check(children <= refused and count(source) and 0 < source <= frame, "Invalid adaptive placement sample")
    if draw is None:
        return report("survey_only")
    return report("current" if source == frame else "delayed")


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


SURFACES = ("rigid", "skinned", "leaf")
CARD_OWNERS = ("static", *SURFACES)
FALLBACK_OWNERS = ("posed_people", "skinned_figures_and_groves", "other_or_invalid")


def surface_classes(cache, counters, gi, directional):
    """Reconcile per-instance registration and per-lookup GPU counters separately."""
    reg, population = cache["registration_by_class"], cache["population"]
    check(set(reg) == set(CARD_OWNERS + FALLBACK_OWNERS), "Missing or unknown registration class")
    for kind, row in reg.items():
        submitted, admitted, rejected = counts(row, "submitted admitted fallback")
        check(submitted == admitted + rejected and (kind in CARD_OWNERS or not admitted),
              f"Invalid {kind} card registration")
    meshes, rigid, supported = counts(cache, "mesh_cards rigid_dynamic supported_candidates")
    total, capacity, excess, unavailable = counts(population, "submitted capacity over_capacity unavailable")
    check(sum(row["submitted"] for row in reg.values()) == total == supported + unavailable
          and sum(row["admitted"] for row in reg.values()) == meshes == min(capacity, supported)
          and meshes + excess == supported and reg["rigid"]["admitted"] == rigid,
          "Inconsistent surface population or capacity")
    check(counts(population, "leaf_instances skinned_instances skinned_admitted "
                 "posed_figures_and_groves invalid_bounds_or_unsupported") == [
                     reg["leaf"]["submitted"], reg["skinned"]["submitted"], reg["skinned"]["admitted"],
                     reg["skinned_figures_and_groves"]["submitted"],
                     reg["posed_people"]["submitted"] + reg["other_or_invalid"]["submitted"]],
          "Surface registration disagrees with instance classes")
    split = ("shadow_leaf_twins", "geometric_blades", "admitted_blades")
    if any(k in population for k in split):
        check(all(k in population for k in split), "Incomplete geometric blade population")
        twins, blades, admitted = counts(population, " ".join(split))
        check(twins + blades == reg["leaf"]["submitted"] and admitted == reg["leaf"]["admitted"] <= blades,
              "Shadow-only leaf twins cannot own cards")
    else:
        # Pre-blade archives counted only shadow twins, never geometric owners.
        check(not reg["leaf"]["admitted"], "No geometric blade registration")
        blades = 0
    skin = supported - reg["static"]["submitted"] - reg["rigid"]["submitted"] - blades
    check(reg["skinned"]["admitted"] <= skin <= reg["skinned"]["submitted"],
          "Unsupported instances counted as card candidates")

    classes = counters["coverage_by_class"]
    check(set(classes) == set(CARD_OWNERS + ("posed_person", "other")), "Missing or unknown coverage class")
    rows = []
    for kind, data in classes.items():
        row = counts(data, "captured_texels lookups matched fallback")
        captured, lookups, hits, missed = row
        check(lookups == hits + missed and (not hits or captured)
              and (not captured or kind in CARD_OWNERS and reg[kind]["admitted"]),
              f"Bad {kind} attribution")
        rows.append(row)
    check(list(map(sum, zip(*rows))) == counts(counters, "valid_texels lookups matched fallback"),
          "Card class totals disagree")
    owners = counters.get("lookup_owners")
    if owners is None:
        # Retain the old aggregate rows for inspection. Their owner cannot
        # qualify a pose for the paired GI receiver gate.
        matched = [k for k in SURFACES if classes[k]["matched"] and gi]
        fallback = [k for k in SURFACES if classes[k]["fallback"]]
        scope = "Aggregate only. Updater and GI hits are not distinguished by class."
    else:
        check(isinstance(owners, dict) and set(owners) == set(classes), "Missing or unknown card lookup owner")
        updates = gathers = 0
        for kind, row in owners.items():
            u, m, g, h = counts(row, "updater_lookups updater_matches gi_lookups gi_matches")
            check(m <= u and h <= g and u + g == classes[kind]["lookups"]
                  and m + h == classes[kind]["matched"], f"Invalid {kind} card lookup partition")
            updates += u
            gathers += h
        rays, misses, backfaces = counts(directional, "rays misses backfaces") if directional else (0, 0, 0)
        check(gathers == gi and updates + misses + backfaces == rays,
              "Card classes disagree with the GI gather or directional update")
        matched = [k for k in SURFACES if owners[k]["gi_matches"]]
        fallback = [k for k in SURFACES if owners[k]["gi_lookups"] > owners[k]["gi_matches"]]
        scope = "GI gather lookups excluding the updater. Leaf sides and final visible pixels are unresolved."
    result = evidence(len(matched) == len(fallback) == len(SURFACES), scope,
                      dict(registration=reg, population=population, coverage=classes, lookup_owners=owners),
                      counters["fallback"])
    result.update(matched_classes=matched, fallback_classes=fallback, class_gi=owners is not None)
    if result["state"] != "measured" and counters["matched"]:
        result["state"] = "partial"
    return result


def surface_summary(poses):
    """A pose set may span a street, a person and a grove in the same run."""
    rows = [(p["name"], p["tasks"]["P-L08"]) for p in poses]
    classes = {}
    unscoped = [name for name, row in rows if not row.get("class_gi")]
    for kind in SURFACES:
        matches = [name for name, row in rows if row.get("class_gi") and kind in row["matched_classes"]]
        fallbacks = [name for name, row in rows if row.get("class_gi") and kind in row["fallback_classes"]]
        classes[kind] = dict(state="measured" if matches and fallbacks else "partial",
                             matched_poses=matches, fallback_poses=fallbacks)
    missing = [k for k, v in classes.items() if v["state"] != "measured"]
    incomplete = [p["name"] for p in poses if p["state"] != "recorded"]
    return dict(state="partial" if missing or incomplete or unscoped else "measured",
                missing=missing, unrecorded_poses=incomplete, unscoped_poses=unscoped, classes=classes)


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
    retained = verified = 0
    if "retained_raster_hits" in m or "retained_confirmed_hits" in m:
        retained, verified = counts(m, "retained_raster_hits retained_confirmed_hits")
        check(retained + verified <= reuse, "Raster history exceeds retained intersections")
    selected = cache.get("capture_settings")
    if selected is not None:
        check(type(selected["multiview"]) is bool and type(selected["shared_lights"]) is bool
              and (selected["multiview"] or not (cache["multiview"]["active"] or covered or retained or verified)),
              "Disabled multiview path still owns a page")
        out["card_settings"] = selected
    tasks["P-L07"] = evidence(raster or retained,
                              "Raster-only intersections, new or retained. Confirmations used a ray.",
                              dict(multiview=m, source=cache["multiview"], pages=pages, valid=valid,
                                   invalid=invalid, outside=outside, settings=selected),
                              fallback or confirmed or verified)
    tiles = c["direct_lighting"]
    binned, other, shared, point, prepared, stale = counts(
        tiles, "binned_tiles unbinned_tiles shared_word_reads point_word_reads prepared_words stale_words")
    check(not stale and binned + other == pages*4 and prepared <= binned*32
          and (not shared or prepared), "Stale or invalid tile words")
    if selected is not None and not selected["shared_lights"]:
        check(not (binned or prepared or shared), "Point lookup still used a shared light mask")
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
    tasks["P-L08"] = surface_classes(cache, c, gi, directional)
    out["cards"] = dict(generation=gen, pages=pages, captured_texels=valid, lookups=lookups,
                        matched=hits, updater_matches=updates, gi_gather_matches=gi, fallback=missed)


def empty(reason, fallback=False):
    return {k: evidence(False, MISSING.get(k, reason), None, fallback and k not in MISSING)
            for k in TASKS}


def vector(row, key, size):
    v = row[key]
    check(isinstance(v, list) and len(v) == size and all(map(number, v)), f"Invalid {key} vector")
    return v


def check_cell(row, key, dims):
    cell = vector(row, key, len(dims))
    check(all(count(x) and x < d for x, d in zip(cell, dims)), f"Out-of-bounds {key}")


def volume_observation(v):
    dims = vector(v, "dims", 3)
    cells, lit, dim, both = counts(v, "cells lit attenuated lit_and_attenuated")
    lo, hi = vector(v, "transmission_range", 2)
    check(v["owner"] == "lit_fog_sky_resolve" and all(map(count, dims)) and math.prod(dims) == cells > 0
          and both <= min(lit, dim) and lit + dim - both <= cells and 0 <= lo <= hi <= 1
          and (dim > 0) == (lo < 1) and (dim < cells) == (hi == 1), "Invalid integrated fog coverage")
    s = v["sample"]
    check((s is not None) == (both > 0), "Missing or stale fog sample")
    if s is not None:
        check_cell(s, "cell", dims)
        rgb = vector(s, "linear_rgb", 3)
        t = s["transmission"]
        check(min(rgb) >= 0 and max(rgb) > 0 and number(t) and lo <= t <= hi and t < 1,
              "Invalid fog radiance or transmission")
    return evidence(both, "Lit and attenuated volume cells before sky resolve. No final receiver attribution.", v)


def pane_observation(v):
    dims = vector(v, "size", 2)
    pairs, selected, shifted, changed = counts(v, "ordered mirror_selected nonzero_slab_shift changed_backing")
    check(all(map(count, dims)) and math.prod(dims) > 0
          and sum(counts(v, "no_writer single more_than_two invalid_pair ordered")) == math.prod(dims)
          and selected <= pairs and changed <= shifted <= pairs, "Invalid glass coverage")
    examples = [("ordered_sample", pairs), ("changed_sample", changed)]
    # Prior devices reported depth pairs only. Require a complete set of
    # new observations before treating any pair as two distinct slabs.
    fields = "closed_slabs double_shift double_changed"
    if set(v).intersection(fields.split() + ["double_changed_sample"]):
        check(set(fields.split() + ["double_changed_sample"]) <= v.keys(), "Incomplete closed slab evidence")
        closed, both, double = counts(v, fields)
        check(double <= both <= closed <= pairs and both <= shifted and double <= changed
              and both - double <= shifted - changed, "Invalid closed slab counts")
        examples.append(("double_changed_sample", double))
    for key, total in examples:
        s = v[key]
        check((s is not None) == (total > 0), "Missing or stale glass pair")
        if s is None:
            continue
        check_cell(s, "pixel", dims)
        front, rear = vector(s, "depth_m", 2)
        mirror = vector(s, "mirror_m", 2)
        pick = s["selected_mirror_m"]
        check(number(s["opaque_depth_m"]) and 0 < front < rear < s["opaque_depth_m"]
              and min(mirror) > 0 and number(pick) and pick in [0, *mirror]
              and (not pick or selected) and (pick or selected < pairs), "Invalid pane order or mirror")
        through = vector(s, "through", 2)
        t = s["combined_through"]
        backing = vector(s, "backing_rgb", 3)
        straight = vector(s, "straight_term_rgb", 3)
        resolved = vector(s, "resolved_term_rgb", 3)
        check(min(backing + straight + resolved) >= 0 and min(through) >= 0 and max(through) <= 1
              and number(t) and 0 <= t <= 1 and abs(t - math.prod(through)) <= 1e-6
              and all(math.isclose(x * t, y, rel_tol=1e-6, abs_tol=1e-8) for x, y in zip(backing, straight)),
              "Invalid transmitted backing")
        entry_shift = vector(s, "front_shift_px", 2)
        rear_shift = vector(s, "rear_shift_px", 2)
        moved = any(entry_shift + rear_shift)
        check((not moved or shifted) and (moved or shifted < pairs) and (straight == resolved or changed)
              and (key == "ordered_sample" or (moved and straight != resolved)), "Invalid refraction witness")
        if key == "double_changed_sample":
            a, b = vector(s, "exit_depth_m", 2)
            faces = vector(s, "face_through", 4)
            check(front < a < rear < b < s["opaque_depth_m"] and any(entry_shift) and any(rear_shift)
                  and 0 < min(faces) and max(faces) <= 1
                  and all(abs(math.prod(faces[i:i + 2]) - value) <= 1e-6
                          for i, value in zip((0, 2), through)), "Invalid closed slab transmission or depth")
    return evidence(pairs, "Ordered interfaces at a pixel. A slab can supply both. Mirror history is separate.", v)


def closed_panes(observed):
    """Narrow a validated pane_observation to the actual four-interface witness."""
    v = observed["counters"]
    if v is None:
        return observed
    sample = v.get("double_changed_sample")
    if sample is None:
        return evidence(False, "No changed transmission through two closed slabs", v)
    # Mirrors elsewhere in the frame cannot establish reflection at this pixel.
    # Match lr_pane_mirror including the attenuation of the rear reflection,
    # float32 rounding and the front pane winning ties.
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    front, rear = sample["through"]
    weights = f32(1 - front), f32(front * f32(1 - rear))
    mirror = sample["selected_mirror_m"]
    if not mirror or not max(weights):
        return evidence(False, "No selected reflection in the two-slab sample", v)
    check(mirror == sample["mirror_m"][int(weights[1] > weights[0])], "Wrong dominant glass mirror")
    faces = sample["face_through"]
    total = sample["combined_through"]
    if not min(front, rear, total) or not any(sample["resolved_term_rgb"]):
        return evidence(False, "No transmitted energy at the selected glass sample", v)
    check(all(math.isclose(a * b, t, rel_tol=1e-6) for a, b, t in
              ((faces[0], faces[1], front), (faces[2], faces[3], rear), (front, rear, total))),
          "Inconsistent closed slab energy")
    return evidence(True, "Two closed slabs, changed transmitted backing and a dominant mirror. "
                    "This does not measure acceptance of mirror history.", v)


def transmission(tasks, support):
    for key, task, observe in (("glass_layers", "P-L18", pane_observation),
                               ("translucency_volume", "P-L17", volume_observation)):
        if key not in support:
            continue
        v = support[key]
        if v["state"] == "unavailable":
            check(set(v) == {"state", "reason"} and isinstance(v["reason"], str) and v["reason"].strip(),
                  f"Stale {key} data")
            tasks[task] = evidence(False, v["reason"], None, True)
        else:
            check(v["state"] == "measured", f"Unknown {key} state")
            tasks[task] = observe(v)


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
    transmission(out["tasks"], support)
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
    if "probe_sampling" in lumen:
        out["survey_only"]["probe_sampling"] = probe_sampling(lumen["probe_sampling"])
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


def radiance_schedule(coverage, counters, frame):
    """Attribute the scheduled prefix to grids. Hole repair owns the unassigned tail."""
    if coverage is None:
        return None
    schedule = coverage["cascade_schedule"]
    check(counters is not None and coverage["active"] is True and count(coverage["frames"])
          and coverage["frames"] == frame and schedule["valid"] is True, "Stale radiance schedule")
    grids = schedule["grids"]
    parts = (coverage["first_cell"], coverage["grids"], coverage["spacing_m"], coverage["last_updates"], grids)
    check(all(len(rows) == 3 for rows in parts), "Missing radiance cascade")
    total, = counts(schedule, "unassigned_rays")
    pending = 0
    levels = []
    for cell, dims, spacing, updates, grid in zip(*parts):
        cells, covered, waiting, rays, scrolled = counts(
            grid, "cells scheduled_since_placement pending_cells scheduled_rays scrolled_cells")
        check(len(cell) == len(dims) == 3 and all(type(c) is int for c in cell)
              and all(count(d) and d for d in dims) and number(spacing) and spacing > 0
              and cells == math.prod(dims) == covered + waiting and scrolled <= cells
              and count(updates) and rays == updates * 64
              and number(grid["coverage"]) and math.isclose(grid["coverage"], covered / cells)
              and number(grid["rays_per_cell"]) and math.isclose(grid["rays_per_cell"], rays / cells),
              "Invalid cascade placement, density or schedule")
        pending += waiting
        total += rays
        levels.append(dict(origin=cell, dimensions=dims, spacing_m=spacing, **grid))
    check(count(coverage["pending_cells"]) and coverage["pending_cells"] == pending
          and total == counters["rays"], "Cache schedule and observed trace differ")
    return dict(frame=frame, grids=levels, history=coverage["history"], refinement=coverage["refinement"],
                unassigned_rays=schedule["unassigned_rays"], scope="Scheduled cells only. "
                "GPU retention and gather acceptance are observed across all levels.")


def radiance_scroll(series):
    """An overlap describes world cells that could survive a scroll, independent of GPU rejection."""
    previous = None
    events = []
    for row in series:
        current = row.get("radiance_schedule")
        if previous and current:
            check(current["frame"] > previous["frame"], "Repeated radiance draw")
            for level, (a, b) in enumerate(zip(previous["grids"], current["grids"])):
                check(a["dimensions"] == b["dimensions"] and a["spacing_m"] == b["spacing_m"],
                      "Incompatible radiance placement")
                delta = [y - x for x, y in zip(a["origin"], b["origin"])]
                if any(delta):
                    common = math.prod(max(0, size - abs(d)) for size, d in zip(b["dimensions"], delta))
                    events.append(dict(frame=row["frame"], level=level, delta_cells=delta,
                                       common_world_cells=common, new_world_cells=b["cells"] - common,
                                       reset=current["history"]["last_reset_frame"] > previous["frame"],
                                       decisions=row["tasks"]["P-L13"]["counters"]["refinement"]))
        previous = current
    return events


def world_counters(out, cache):
    """Recent hit answers have their own GI clock. Only reuse establishes a hit here."""
    if cache is None or "observation_epoch" not in cache:
        return
    active, requested = cache["active"], cache["requested"]
    check(all(type(cache[k]) is bool for k in ("active", "requested", "compiled")), "Bad cache flags")
    epoch, now = cache["observation_epoch"], cache["observation_frame"]
    answers = cache["cell_answers"]
    if not active:
        check(epoch is None and now is None and answers is None and cache["reason"],
              "Inactive world cache with stale answers or no reason")
        out["tasks"]["P-L14"] = evidence(False, cache["reason"], {}, requested)
    else:
        check(requested and cache["compiled"] and cache["reason"] is None and
              count(epoch) and count(now) and now < 2**32, "Bad world-cache clock")
        counts(cache, "cold_frames warm_frames")
        reads = {}
        reused = False
        for name in ("probes", "listed"):
            sample = answers[name]
            if sample is None:
                continue
            frame, hits, _, writers, shared, retained = counts(sample, "frame hits misses writers shared retained")
            age = (now - frame) % (2**32)
            check(frame < 2**32 and age <= 4 and writers <= hits and writers + shared + retained > 0,
                  "Stale or impossible world-cache read")
            check(cache["reset"] is None or (age == 0 and retained == 0), "World-cache read crossed reset")
            reads[name] = dict(sample, age=age, epoch=epoch)
            reused |= shared + retained > 0
        out["tasks"]["P-L14"] = evidence(reused, "Recent GI samples, separated by producer and epoch. "
                                          "Success requires a shared or retained answer.", reads)
    out["world_cache"] = cache


def clip_cards(row):
    """Validate the same one-draw counters as stills without a second visibility capture."""
    s = row["lumen_evidence"]
    tick = row["sim_frame"]
    check(count(tick) and s["shot_frame"] == tick, "Wrong clip draw")
    state, draw = s["status"], s["draw_submissions"]
    out = dict(state=state, tasks=empty(state, True), frame=tick,
               submissions=submissions(draw, tick, s["regional"]))
    if state != "recorded":
        check(state in ("no_surface_cache_or_gi", "gi_not_traced", "no_card_capture")
              and not any(k in s for k in ("surface_cache", "gi_card_matches")), "Invalid clip fallback")
        return out
    cache = s["surface_cache"]
    cards(out, s, cache, draw, cache["counters"], cache["radiosity"]["counts"],
          cache["radiance_cache"], cache["final_gather"])
    check(count(s["gi_trace"]) and s["gi_trace"] > 0, "Missing clip trace")
    out["gi_trace"] = s["gi_trace"]
    return out


def clip_observation(row, *, previous=None, adaptive_requested=None):
    out = clip_cards(row)
    if out["state"] != "recorded":
        return out
    s, lumen = row["lumen_evidence"], row["lumen"]
    draw, cache = s["draw_submissions"], s["surface_cache"]
    world_counters(out, lumen.get("world_cache"))
    out["radiance_schedule"] = radiance_schedule(lumen.get("radiance_coverage"), cache["radiance_cache"],
                                                   draw["passes"]["radiance_cache"]["after"])
    gather = lumen["final_gather"]
    owner = gather["owner"]
    for k, name, task in (("lite", "lumen-lite", "P-L11"), ("restir", "lumen-restir-gather", "P-L12")):
        check(gather[k]["active"] is (owner == name) and
              (owner == name or not sum(out["tasks"][task]["counters"].values())), "Gather ownership mismatch")
    out.update(owner=owner, history=lumen["history"], denoiser=row["lumen_denoiser"])
    out["probes"] = probe_sampling(lumen["probe_sampling"], out, previous, adaptive_requested)
    return out


def clip_taps(samples):
    """Use native linear values from the same half-rate texel on both sides."""
    layers = samples["layers"]
    taps = []
    for i in range(len(samples["uv"])):
        def tap(key):
            layer = layers[key]
            p = layer["patches"][i]
            check(len(layer["patches"]) == len(samples["uv"]) and len(p["rgba"]) == 4
                  and all(map(number, p["rgba"])) and len(p["pixel"]) == 2
                  and all(count(x) and x < size for x, size in zip(p["pixel"], layer["size"])),
                  "Invalid clip lighting tap")
            return p["pixel"], p["rgba"]
        p, normal = tap("normal")
        q, env = tap("environment")
        hp, d = tap("gi_depth")
        at, gi = tap("gi_irradiance")
        check(p == q and hp == at == [x//2 for x in p], "Misaligned GI tap")
        # A half-rate trace starts at the upper left full-resolution pixel.
        # Do not assign a neighbouring material to a reflection.
        spec = None
        if all(k in layers for k in ("ray_depth", "ray_radiance")):
            rp, z = tap("ray_depth")
            rr, rgb = tap("ray_radiance")
            check(rp == rr and (rp == hp or "reflection_filter" in samples), "Misaligned reflection tap")
            if z[0] > 0 and rp == hp and p == [2*x for x in hp]:
                spec = (z[0], sum(a*b for a, b in zip(rgb, (.2126, .7152, .0722))))
        value = sum(a*b for a, b in zip(gi, (.2126, .7152, .0722))) if d[0] > 0 else None
        taps.append(dict(pixel=p, normal=normal, roughness=abs(env[3]), depth=d[0], gi=value, reflection=spec))
    return taps


def temporal_comparison(series, reference, *, gi_frames=False):
    """Differences in stored linear radiance. A control is not ground truth."""
    from statistics import pvariance
    check(len(series) == len(reference) > 1, "Clip length mismatch")

    def describe(v):
        return dict(count=len(v), mean_signed=sum(v)/len(v) if v else None,
                    mean_absolute=sum(map(abs, v))/len(v) if v else None)

    differences = []
    frame_errors = []
    prior_errors = {}
    steady = []
    groups = {}
    rejected = 0
    reflected = {"mirror": [], "glossy": [], "rough": []}
    transitions = []
    previous = {}
    for n, (a, b) in enumerate(zip(series, reference)):
        check(a["view"] == b["view"] and a["uv"] == b["uv"] and len(a["taps"]) == len(b["taps"]),
              "Unmatched clip samples")
        errors = {}
        lens = json.dumps(a["view"].get("lens"), sort_keys=True)
        for i, (x, y) in enumerate(zip(a["taps"], b["taps"])):
            key = (tuple(a["view"]["camera"]), lens, a["view"]["time_of_day"], i,
                   tuple(x["pixel"]), x.get("probe_owned"), y.get("probe_owned"))
            check(x["pixel"] == y["pixel"], "Unmatched receiver address")
            if (x["normal"] != y["normal"] or x["roughness"] != y["roughness"]
                    or x["depth"] != y["depth"] or x["gi"] is None or y["gi"] is None):
                rejected += 1
                previous.pop(i, None)
                continue
            differences.append(x["gi"] - y["gi"])
            if gi_frames:
                errors[i, tuple(x["pixel"])] = differences[-1]
            group = groups.setdefault(key, [])
            if group and (group[-1][0] != n - 1 or x["normal"] != group[-1][1]["normal"]
                          or x["roughness"] != group[-1][1]["roughness"]
                          or abs(x["depth"]-group[-1][1]["depth"]) > .001*x["depth"]):
                if len(group) >= 3:
                    steady.append(group)
                groups[key] = group = []
            group.append((n, x, y))
            r, s = x["reflection"], y["reflection"]
            if r is not None and s is not None and r[0] == s[0]:
                bucket = "mirror" if x["roughness"] < .06 else "glossy" if x["roughness"] < .4 else "rough"
                delta = r[1]-s[1]
                reflected[bucket].append(delta)
                old = previous.get(i)
                if old and (abs(old[0]-r[0]) > .05*r[0] or old[1] != bucket):
                    transitions.append(dict(frame=n, tap=i, before=old[1], after=bucket, difference=delta))
                previous[i] = (r[0], bucket)
            else:
                previous.pop(i, None)
        if gi_frames:
            changes = [v - prior_errors[k] for k, v in errors.items() if k in prior_errors]
            frame_errors.append(dict(frame=a["view"]["sim_frame"], difference=describe(errors.values()),
                                     change_vs_control=describe(changes)))
            prior_errors = errors
    steady.extend(v for v in groups.values() if len(v) >= 3)

    return dict(scope="Matched half-rate linear samples. Relative to the control. Depth or roughness changes "
                      "mark candidate transitions only. Repeated poses can still include moving lights.",
                gi=describe(differences), rejected=rejected,
                **({"gi_frames": frame_errors} if gi_frames else {}),
                stationary=[dict(start=g[0][0], end=g[-1][0], pixel=g[0][1]["pixel"],
                                 mean_signed=sum(p[1]["gi"] - p[2]["gi"] for p in g) / len(g),
                                 variance=pvariance(p[1]["gi"] for p in g),
                                 reference_variance=pvariance(p[2]["gi"] for p in g)) for g in steady],
                reflection={k: describe(v) for k, v in reflected.items()}, transitions=transitions)


def gather_support(row, out, enabled):
    """Check the native half-rate ownership plane, including the selected stencil bits."""
    samples = row["light_samples"]
    route = samples.get("gi_route") or {}
    if route.get("status") != "recorded":
        return []
    size = out["view"]["size"]
    check(route["active"] == size and len(route["patches"]) == len(out["taps"]), "Invalid GI support extent")
    stamp = route.get("contact")
    if stamp is not None:
        check(stamp["scene_frame"] == out["scene_frame"] and stamp["gi_trace"] == out["gi_trace"]
              and stamp["gi_frame"] == out["probes"]["gi_frame"], "Stale gather support")
    limit = math.prod((d+15)//16 for d in size)*16
    supported = []
    for i, (patch, tap) in enumerate(zip(route["patches"], out["taps"])):
        p = tap["pixel"]
        depth = samples["layers"]["gi_depth"]["patches"][i]
        hp = depth["pixel"]
        check(p == patch["raster_pixel"] and hp == patch["half_pixel"], "Misaligned gather support")
        if tap["gi"] is None or patch["gather"] == "unclassified":
            continue
        key, mask = counts(patch, "donor_key ownership_mask")
        check([key, mask] == depth["rgba"][2:] and mask <= 511 and key < limit
              and patch["gather"] == ("screen_probes" if key else "per_receiver")
              and patch["filtered_rgb"] == samples["layers"]["gi_irradiance"]["patches"][i]["rgba"][:3],
              "Mismatched GI ownership plane")
        bit = p[0] - 2*hp[0] + 3*(p[1] - 2*hp[1])
        owns = bool(mask & 1 and mask & (1 << bit))
        check(patch["owns_pixel"] is owns, "Mismatched GI ownership mask")
        if key:
            check(key & 15 and (not enabled or (key & 15) in (1, 2, 4, 8)), "Invalid selected donor mask")
            if owns:
                tap["probe_owned"] = True
                supported.append(p)
    return supported


def gi_draw(row, out, switch, enabled, previous):
    """Bind lifetime capabilities to the sampled GI draw. Keep real fallback distinct from missing data."""
    if out["state"] != "recorded":
        return dict(gap=out["state"])
    if not out["taps"]:
        return dict(gap="no aligned GI samples")
    lumen = row["lumen"]
    prior = (previous or {}).get("gi_draw", {})
    trace = out["gi_trace"]
    if "gi_trace" in prior:
        check(0 < trace - prior["gi_trace"] <= out["frame"] - previous["frame"], "Stale GI trace")
    proof = dict(gi_trace=trace, owner=out["owner"], gap=None)
    if switch == GATHER:
        route = lumen["final_gather"]["restir"]
        check(route["requested"] is enabled and (enabled or route["active"] is False),
              "Wrong ReSTIR gather request")
        proof.update(out["tasks"]["P-L12"]["counters"], history=route["history"],
                     supported=gather_support(row, out, route["active"]))
        if out["owner"] != (GATHER if enabled else "screen probes") or any(
                out["submissions"][k] != "submitted" for k in ("screen_probes", "probe_visibility")):
            proof["gap"] = route["reason"] or "missing guarded screen probes"
        elif enabled:
            check(route["specialized"] is True and route["supported"] is True and route["reason"] is None
                  and counts(route, "submitted_frames") == [trace], "Stale ReSTIR gather submission")
            history = route["history"]
            if history is None or history["full"] is not True:
                proof["gap"] = "no full proposal history"
            else:
                layers = row["light_samples"]["layers"]
                size = layers["gi_depth"]["size"]
                check(size == layers["gi_irradiance"]["size"] and len(size) == 2 and all(count(x) and x for x in size)
                      and counts(history, "bytes") == [math.prod(size) * 16], "Wrong ReSTIR history allocation")
        else:
            check(route["specialized"] is False and route["history"] is None
                  and counts(route, "submitted_frames") == [0], "Disabled ReSTIR gather remained allocated")
        return proof

    status = lumen["radiance_cache"]
    schedule = out["radiance_schedule"]
    check(status["requested"] is enabled, "Wrong directional field request")
    cache = row.get("radiance_cache")
    if cache is None or status["supported"] is not True:
        return dict(proof, gap="no shared radiance cache")
    frames, traces, probes = counts(cache, "frames traced_frames probes_updated")
    check(traces <= frames, "Invalid radiance trace clock")
    proof.update(traces=traces, probes=probes)
    if not traces or not probes:
        proof["gap"] = "no cache trace"
    if "traces" in prior:
        check(0 < traces - prior["traces"] <= out["frame"] - previous["frame"]
              and probes > prior["probes"], "Stale shared radiance cache")
    if enabled:
        if schedule is None or status["active"] is not True:
            return dict(proof, gap=status["reason"] or "no native radiance schedule")
        frame = schedule["frame"]
        check(counts(status, "submitted_frames") == [frame] and traces == frame, "Stale native field clock")
        last, age = counts(schedule["history"], "last_reset_frame frames_without_reset")
        check(last <= frame and age == frame - max(last, 1), "Inconsistent field reset age")
        measured = out["tasks"]["P-L13"]
        if measured["counters"]["refinement"]["retained"]:
            check(age > 0 and schedule["refinement"]["eligible"] is True, "Retained cold or disabled field rays")
        proof.update(state=measured["state"], cold=age == 0)
    else:
        check(status["active"] is False and schedule is None and out["submissions"]["radiance_cache"] == "disabled"
              and counts(status, "submitted_frames") == [0], "Native field still active on control")
    return proof


def gi_pair(series, reference, result, enabled, switch):
    """The ownership plane identifies sampled donors. Field reuse counters cover the entire draw."""
    on, off = (series, reference) if enabled else (reference, series)
    draws = [dict(frame=a["frame"], enabled=a["gi_draw"], control=b["gi_draw"]) for a, b in zip(on, off)]
    gaps = [d["frame"] for d in draws if d["enabled"]["gap"] or d["control"]["gap"]]
    matched = {g["frame"]: g for g in result.get("gi_frames", []) if g["difference"]["count"]}
    summary = dict(draws=draws, incomplete_frames=gaps, matched_frames=len(matched))
    if switch == GATHER:
        accepted = [d["enabled"].get("receivers", 0) > 0 and d["frame"] in matched
                    for d in draws]
        # Do not credit a stationary hold measured only on the ordinary fallback.
        holds = 0
        for g in result.get("stationary", []):
            g["supported_gather"] = all(accepted[n] and all(
                g["pixel"] in draws[n][arm].get("supported", []) for arm in ("enabled", "control"))
                for n in range(g["start"], g["end"] + 1))
            holds += g["supported_gather"]
        summary.update(accepted_frames=sum(accepted), stationary_windows=holds)
    else:
        check(all(d["enabled"].get("owner") == d["control"].get("owner") for d in draws
                  if d["frame"] not in gaps), "Field control changed the GI estimator")
        events = radiance_scroll(on)
        moving = {b["frame"] for a, b in zip(on, on[1:]) if a["view"]["camera"][:3] != b["view"]["camera"][:3]}
        usable = {e["frame"] for e in events if not e["reset"] and e["common_world_cells"]} & moving
        changes = [matched[f] for f in sorted(usable) if f in matched and matched[f]["change_vs_control"]["count"]]
        summary.update(scrolls=len(events), scroll_comparisons=changes,
                       cold_frames=sum(d["enabled"].get("cold", False) for d in draws),
                       reuse_frames=sum(d["enabled"].get("state") == "measured" and d["frame"] in matched
                                        for d in draws))
    return summary


def gi_summary(comparisons, switch):
    clips = [row["gi_pair"] for row in comparisons]
    gaps = []
    if any(c["incomplete_frames"] for c in clips):
        gaps.append("incomplete runtime evidence")
    if switch == GATHER:
        if not any(c["stationary_windows"] for c in clips):
            gaps.append("no matched stationary window with supported ReSTIR receivers")
        scope = ("Signed GI difference and stationary variance relative to the paired sampler. "
                 "Full history storage does not prove reuse of any particular proposal.")
    else:
        if not any(c["reuse_frames"] for c in clips):
            gaps.append("no warm draw with retained directions and accepted energy")
        if not any(c["scroll_comparisons"] and c["reuse_frames"] for c in clips):
            gaps.append("no clip with both warm reuse and matched GI changes across overlapping non-reset scrolls")
        scope = ("Native field versus ordinary cache. Changes compare successive screen taps relative to the control. "
                 "Coverage and ray density are scheduled by level. Actual GPU reuse is aggregate. "
                 "A scroll can fall back even when another draw reuses light.")
    return dict(paired=True, state="partial" if gaps else "measured", gaps=gaps, scope=scope)


def clip_grid(folder, meta):
    if "clip_light_grid" not in meta:
        return None
    from .proof import CLIP_LIGHT_GRID
    from .light_receipts import digest
    record = meta["clip_light_grid"]
    check(record["path"] == "capture/light-grid.json", "Unexpected clip light grid")
    path = folder / record["path"]
    data = path.read_bytes()
    grid = CLIP_LIGHT_GRID
    if "contact_source" in record:
        from .contact_pixels import corner_grid
        source = record["contact_source"]
        check(meta.get("lumen_clip_evidence") is True and source["path"] == "capture/contact-source.json",
              "Unexpected contact source")
        raw = (folder / source["path"]).read_bytes()
        check(digest(raw) == source["sha256"], "Changed contact source")
        size, grid = corner_grid(raw)
        check(size == source["size"], "Changed contact extent")
    check(digest(data) == record["sha256"] and json.loads(data) == grid, "Changed clip light grid")
    return grid


def check_grid(uv, grid):
    if grid is not None:
        check(len(uv) == len(grid) and all(
            len(pair) == 2 and all(number(v) and abs(v - x) <= 1e-7 for v, x in zip(pair, expected))
            for pair, expected in zip(uv, grid)), "Incorrect clip lighting coordinates")


def clip_series(folder, spec, commit, vsm, flags, grid=None, *, contact_identity=None, card_identity=None,
                gi_identity=None, probe_identity=None, probe_role=None, reflection_identity=None):
    from .light_receipts import clip_frame, clip_sequence, flag
    from . import reflection_receipts, radiosity_receipts
    doc = read(folder / (spec["name"] + ".json"))
    step = clip_sequence(spec, doc, commit, vsm)
    paired_identity = next((x for x in (contact_identity, card_identity, gi_identity, probe_identity, reflection_identity)
                            if x is not None), None)
    if paired_identity is not None:
        from . import contact_pixels, sun_reuse
        line = sun_reuse.clip_command(folder, doc, commit, paired_identity)
        if reflection_identity is not None:
            reflection_receipts.capture(reflection_identity, spec, doc)
        if card_identity is not None and card_identity["switch"] == radiosity_receipts.DIRECT:
            # Only the authenticated settings value varies. Each frozen path
            # was checked against its own output directory by clip_command.
            request = line[1 + len(card_identity["defaults"]):-2]
            for key in ("--clip", "--settings-layer"):
                request[request.index(key)+1] = "<frozen>"
            check(request == card_identity.setdefault("request", request), "Different card lighting request")
        context = {k: doc.get(k) for k in ("look_debug", "sky_state_input", "weather", "rail_time_s", "sun_clock")}
        environments = paired_identity.setdefault("environments", {})
        check(context == environments.setdefault(spec["name"], context), "Unmatched clip environment")
    for name, requested in flags.items():
        if name not in radiosity_receipts.SETTINGS:
            check(flag(doc["command_line"], name) is requested, "Clip switch differs from the recorded request")
    series = []
    previous = None
    for n, row in enumerate(doc["frames"]):
        tick = n * step
        view = clip_frame(folder, spec, doc, row, n, tick)
        sha = view.pop("sha256")
        view.update(size=[doc["width"], doc["height"]], time=doc["world_time_s"], day=doc["day_of_year"])
        sample = row["light_samples"]
        check_grid(sample["uv"], grid)
        serial = sample["frame"]
        check(count(serial) and (previous is None or serial == previous + step), "Missing or repeated light frame")
        previous = serial
        out = clip_observation(row, previous=series[-1] if series else None,
                               adaptive_requested=flags.get("lumen-adaptive-probes"))
        out.update(name=spec["name"] + "/" + str(n), view=view, uv=sample["uv"], scene_frame=serial)
        if contact_identity is not None:
            contact_pixels.attach(out, row, flags["gi-contact"], sha)
        skip = (contact_identity is not None and out["contact_display"]["gap"] == "unaligned_or_missing_gi"
                or gi_identity is not None and (sample.get("gi_route") or {}).get("status") == "unaligned_extent"
                or probe_identity is not None and (sample.get("gi_route") or {}).get("status") != "recorded")
        out["taps"] = clip_taps(sample) if out["state"] == "recorded" and not skip else []
        if probe_identity is not None:
            from . import probe_receipts
            probe_receipts.attach(row, out, probe_role, series[-1] if series else None)
        if contact_identity and contact_identity.get("source") and not out["contact_display"]["gap"]:
            gather_support(row, out, False)
            contact_pixels.bind_taps(out, sample, contact_identity["source"])
        if gi_identity is not None:
            switch = gi_identity["switch"]
            out["gi_draw"] = gi_draw(row, out, switch, flags[switch], series[-1] if series else None)
            if switch == GATHER and not out["gi_draw"]["gap"] and flag(doc["command_line"], "lumen-fallback-list"):
                # ReSTIR forces inline fallback. Enabling the list also changes the control path.
                out["gi_draw"]["gap"] = "fallback list requested on ordinary gather"
        reflection_receipts.attach(out, row, flags.get("lumen-reflections"))
        radiosity_receipts.attach(out, row, flags.get(radiosity_receipts.KEY))
        radiosity_receipts.verify_controls(out, flags)
        if card_identity is not None and "card_probes" in out:
            taps = out["card_probes"]
            cache = row["lumen_evidence"]["surface_cache"]
            check(count(taps["atlas"]) and taps["atlas"] == cache["lifecycle"]["atlas"]
                  and count(taps["frame"]), "Stale multiview probe atlas")
            prior = series[-1].get("card_probes") if series else None
            if prior and taps["atlas"] == prior["atlas"]:
                check(0 < taps["frame"] - prior["frame"] <= step, "Repeated or skipped multiview draw")
        if "world_cache" in out and "lumen-hit-cache" in flags:
            check(out["world_cache"]["requested"] == flags["lumen-hit-cache"], "World-cache request mismatch")
        series.append(out)
    return series


def clip_report(folder, against):
    from .light_receipts import clip_plan, flag
    from . import reflection_receipts, radiosity_receipts

    def plan(root):
        specs, vsm, (commit, args, settings) = clip_plan(root)
        check(read(root / "inputs.json").get("lumen_clip_evidence") is True
              and all(flag(args, k) is True for k in ("light-samples", "scene-light-capture", "devlogs")),
              "Missing clip lighting instrumentation")
        options = ("lumen-lite", "lumen-restir-gather", "lumen-adaptive-probes", "probe-aim-rays",
                   "probe-spatial-filter", "lumen-reflections", "lumen-radiosity", "lumen-radiance-cache", "lumen-hit-cache",
                   "reflected-city", "lumen-surface-cache", "gi-contact")
        flags = {k: flag(args, k) for k in options if flag(args, k) is not None}
        toggles = {"--" + prefix + k for k in options for prefix in ("", "no-")}
        common = [a for a in args if a not in toggles]
        meta = read(root / "inputs.json")
        radiosity_receipts.layer(root, meta, common, flags)
        return specs, commit, vsm, flags, (common, settings, clip_grid(root, meta))

    specs, commit, vsm, flags, common = plan(folder)
    comparisons = []
    contact_identity = card_identity = gi_identity = reflection_identity = None
    if against is not None:
        other, base, ref_vsm, control, ref_common = plan(against)
        check((other, base, ref_vsm, ref_common) == (specs, commit, vsm, common), "Unmatched clip inputs")
        changes = [k for k in flags if flags[k] != control.get(k)]
        check(set(control) == set(flags) and len(changes) == 1, "Change one explicit lighting switch")
        if changes[0] == reflection_receipts.SWITCH:
            reflection_identity = {}
        if changes[0] in PAIRED_GI:
            gi_identity = dict(switch=changes[0])
        if changes[0] in radiosity_receipts.CONTROLS:
            card_identity = dict(switch=changes[0])
        if changes == ["gi-contact"]:
            from . import contact_pixels
            enabled = flags["gi-contact"]
            on, off = (folder, against) if enabled else (against, folder)
            contact_identity = dict(source=contact_pixels.inputs(on, off))
    observations = []
    scrolling = {}
    grid = common[2]
    identities = dict(contact_identity=contact_identity, card_identity=card_identity, gi_identity=gi_identity,
                      reflection_identity=reflection_identity)
    for spec in specs:
        series = clip_series(folder, spec, commit, vsm, flags, grid, **identities)
        observations.extend(series)
        scrolling[spec["name"]] = radiance_scroll(series)
        if against is not None:
            reference = clip_series(against, spec, commit, vsm, control, grid, **identities)
            if any(x is not None for x in (contact_identity, card_identity, gi_identity)) and any(
                    not s["taps"] for s in series + reference):
                result = dict(scope="Missing matched GI taps", gi=None)
            else:
                result = temporal_comparison(series, reference, gi_frames=gi_identity is not None)
            if gi_identity is not None:
                result["gi_pair"] = gi_pair(series, reference, result, flags[changes[0]], changes[0])
            if contact_identity is not None:
                current, disabled = (series, reference) if enabled else (reference, series)
                result["contact_pixels"] = contact_pixels.compare(
                    on, off, current, disabled, contact_identity["source"])
            result["reference_scrolls"] = radiance_scroll(reference)
            result["reflection_filter"] = reflection_receipts.compare(series, reference, changes[0])
            if card_identity is not None:
                result["card_capture"] = radiosity_receipts.compare_capture(
                    series, reference,
                    multiview=flags[changes[0]] if changes[0] == radiosity_receipts.MULTIVIEW else None,
                    direct=flags[changes[0]] if changes[0] == radiosity_receipts.DIRECT else None)
            if changes[0] == radiosity_receipts.KEY:
                result["radiosity"] = radiosity_receipts.compare(series, reference)
            comparisons.append(dict(name=spec["name"], switch=changes[0], enabled=flags[changes[0]], **result))
    report = dict(mode="clip", commit=commit, observations=observations, comparison=comparisons,
                  radiance_scrolls=scrolling)
    if reflection_identity is not None:
        report["reflection_pair"] = reflection_receipts.summary(comparisons, reflection_identity)
    if gi_identity is not None:
        switch = gi_identity["switch"]
        report["gather_pair" if switch == GATHER else "radiance_pair"] = gi_summary(comparisons, switch)
    if card_identity is not None:
        if card_identity["switch"] == radiosity_receipts.MULTIVIEW:
            report["multiview_pair"] = radiosity_receipts.multiview_summary(comparisons)
        else:
            report["card_direct_pair"] = radiosity_receipts.direct_summary(comparisons)
    return report


def regional_cards(folder, info, *, replies=None):
    """Only link atlas generations through presented regional draws on the same flight."""
    from .proof import regional_draw
    commit, = info["commits"].values()
    check(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Missing flight commit")
    poses, cells, atlases = [], [], []
    for name in ("region", "region-across", "region-return"):
        reply = read(folder / (name + ".json")) if replies is None else replies[name]
        gpu = regional_draw(reply, info.get("args") if "package_requested" in reply["rendering"]["regional_clusters_gpu"] else None)
        frame = reply["presented_frame"]
        check(count(frame) and frame > (poses[-1]["frame"] if poses else 0), "Reused regional draw")
        cells.append(gpu["cell"])
        light = reply["rendering"]["planet"]["lighting"]
        card = light["card_history"]
        tasks = empty("No per-ray evidence in regional card history")
        if not card["ready"]:
            check(card["ready"] is False and card.get("fallback"), "Missing regional card fallback")
            result = evidence(False, card["fallback"], card, True)
            atlases.append(None)
        else:
            atlas = card["atlas"]
            first, last = card["first_capture"], card["last_capture"]
            check(card["ready"] is True and light["live"] is True and light["attached"] is True
                  and count(atlas) and atlas not in atlases
                  and count(card["invalidations"]), "Stale or inactive regional atlas")
            for row in (first, last):
                tick, reused, captured = counts(row, "frame reused_pages recaptured_pages")
                check(tick > 0 and reused + captured > 0, "Missing regional page work")
            check(first["reused_pages"] == 0 and first["frame"] <= last["frame"]
                  and (first["frame"] != last["frame"] or first == last),
                  "Reused stale cards on regional entry")
            linked = (not atlases or (atlases[-1] is not None and card["previous_atlas"] == atlases[-1]
                                      and card["cut"] == "tangent frame changed"))
            why = ("Regional atlas replacement was not observed continuously" if not linked else
                   "No warm reuse in the saved draw" if not last["reused_pages"] else
                   "Fresh atlas followed by warm page reuse in this region")
            # The atlas can capture pages while reuse itself has no eligible
            # geometry or lacks the visibility pipeline.
            fallback = card["fallback"]
            check(fallback is None or (isinstance(fallback, str) and fallback.strip() and not last["reused_pages"]),
                  "Regional fallback retained pages")
            result = evidence(linked and last["reused_pages"], fallback or why, card, bool(fallback))
            atlases.append(atlas)
        tasks["P-L06"] = result
        poses.append(dict(name=name, frame=frame, cell=gpu["cell"], revision=reply["revision"], tasks=tasks))
    check(cells[0] != cells[1] and cells[2] == cells[0], "Expected regional crossing and return")
    return dict(mode="regional", commit=commit, observations=poses)


def surface_args(args, enabled, switch="lumen-surface-cache"):
    toggles = ("--no-" + switch, "--" + switch)
    check([arg for arg in args if arg in toggles] == [toggles[enabled]],
          f"Expected one explicit {switch.removeprefix('lumen-')} switch")
    check(args.count("--shots") == 1, "Expected one surface camera")
    return [arg for arg in args if arg not in toggles]


def surface_sources(command, pose):
    """Check necessary launch conditions only. Registration and hits come from the draw."""
    from .light_receipts import flag
    matched = pose["tasks"]["P-L08"].get("matched_classes", ())
    if "skinned" in matched:
        check(flag(command, "rt-scene-match") is True, "Skinned card match without live skin source")
    if "leaf" in matched:
        # Grove tree selection can also come from the settings layer. Geometric
        # blade registration still requires virtual foliage and grove pages.
        check(all(flag(command, f"nanite-{k}") is True for k in ("pages", "lod", "foliage", "groves"))
              and all(flag(command, f"{k}-geometry") is not False for k in ("shared", "virtual"))
              and (flag(command, "cluster-geometry") is not True or flag(command, "virtual-geometry") is True),
              "Leaf card match without geometric grove source")


def surface_view(data, enabled, frames, switch="lumen-surface-cache"):
    command = data["command_line"]
    check(command[-2] == "--out" and command.count("--out") == 1, "Unknown capture command")
    args = surface_args(command[1:-2], enabled, switch)
    # fixed_command checks both capture paths. Compare their digests in the plan.
    for key in ("--shots", "--settings-layer"):
        if key in args:
            args[args.index(key) + 1] = "<frozen input>"
    camera = {**data["resolved"], **data.get("resolved_framed", {})}
    values = [*camera["eye"], camera["yaw_rad"], camera["pitch_rad"], camera["fov_y_deg"],
              data["time_of_day"]]
    check(len(values) == 7 and all(map(number, values)) and all(counts(data, "width height")),
          "Invalid surface camera")
    rt = data["rt"]
    check(rt["gi"]["asked"] is True and rt["gi"]["live"] is True
          and counts(rt["shot"]["gi"], "frames traced_frames") == [frames, frames]
          and data["taa"]["lumen_evidence"]["regional"] is False,
          "Surface comparison needs traced GI on both sides")
    return args, values, data["width"], data["height"], data["weather"], rt["gi"]["config"]


def glass_control(pose, off, data, control):
    """The off view must still trace the same glass, with reprojection disabled."""
    for row, shot in ((pose, data), (off, control)):
        sample = shot["taa"]["lumen_evidence"]
        check(row["state"] == "recorded" and all(row["submissions"][k] == "submitted"
              for k in ("reflections", "rt_reflection_trace", "rt_glass_trace"))
              and all(sample["receivers"]["trace_submissions"][k] == "submitted"
                      for k in ("ray_reflections", "ray_glass")),
              f"{row['name']} missing glass or reflection submission")
    disabled = off["tasks"]["P-L18"]
    check(disabled["state"] == "fallback" and disabled["scope"] == "lumen_glass_reprojection_unavailable",
          "Expected explicit legacy glass fallback")
    task = closed_panes(pose["tasks"]["P-L18"])
    if task["counters"] is not None:
        check(task["counters"]["size"] == [data["width"], data["height"]],
              "Glass target does not match the saved view")
    pose["tasks"]["P-L18"] = task
    pose["glass_control"] = dict(scene_frame=off["scene_frame"], reason=disabled["scope"])


def fixed_light(run, index, frames):
    spec, entry, folder = run["poses"][index], run["checks"][index], run["folder"]
    name = spec["name"]
    data = read(folder / (name + ".json"))
    check(data["file"] == data["taa"]["scene_light"]["png"] == name + ".png"
          and read(folder / (name + ".scene.json")) == data["taa"]["scene_light"],
          "Wrong light-check sidecar")
    return data, light(data, spec, entry, frames)


def verify(path, against=None, earlier=None, *, probe_arms=None, require_lite=False, require_convergence=False):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    info = read(folder / "inputs.json")
    check(not earlier or "path_trace" in info, "Earlier references require a fixed path capture")
    check(not require_convergence or "path_trace" in info, "Convergence requires a fixed path capture")
    check(not probe_arms or ("--clip" in info.get("args", []) and against and not require_lite),
          "Probe arms require adaptive and fixed clip folders")
    if info.get("region_crossing") is True:
        check(folder == path and against is None, "Use one complete regional report")
        return regional_cards(folder, info)
    if "--clip" in info.get("args", []):
        check(folder == path, "Use the full clip report folder")
        if against and (require_lite or probe_arms):
            from . import probe_receipts
            return probe_receipts.compare(folder, Path(against), probe_arms)
        return clip_report(folder, Path(against) if against is not None else None)
    if "path_trace" in info:
        from .lumen_reference import compare
        report = compare(path, against, earlier)
        for row in report["observations"]:
            row["tasks"] = empty("No GI survey in a fixed native path comparison")
            observed = row["convergence"] if require_convergence else row
            row["tasks"]["P-L21"] = evidence(
                observed["state"] == ("decreasing" if require_convergence else "measured"),
                observed["reason"], row["shot"]["history"],
                row["state"] == "fallback")
        return report
    if info.get("editor_check") is True:
        check(against is None, "Cannot pair live editor observations")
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
    from .light_receipts import FRAMES, fixed_command, plan
    run = plan(folder)
    other = None
    glass = False
    if against is not None:
        check(path == folder and Path(against).is_dir(), "Use complete surface capture folders")
        other = plan(Path(against))
        glass = "--glass-reproject" in run["controls"] and "--no-glass-reproject" in other["controls"]
        switch = "glass-reproject" if glass else "lumen-surface-cache"
        check(all(run[k] == other[k] for k in ("poses", "settings", "commit", "reference", "requested"))
              and all(surface_args(run[k], True, switch) == surface_args(other[k], False, switch)
                      for k in ("common", "controls")), f"Unmatched {switch} control inputs")
    poses = []
    previous = 0
    for i, spec in enumerate(run["poses"]):
        name = spec["name"]
        if path != folder and path != folder / (name + ".json"):
            continue
        data, pose = fixed_light(run, i, FRAMES)
        check(pose["scene_frame"] >= previous + FRAMES, f"{name} overlapping frame window")
        previous = pose["scene_frame"]
        if other:
            control, off = fixed_light(other, i, FRAMES)
            try:
                command = fixed_command(run, data)
                fixed_command(other, control)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{name} surface build or command changed: {exc}") from exc
            check(run["exe_sha256"] == other["exe_sha256"], "Different surface executables")
            check(pose["scene_frame"] == off["scene_frame"]
                  and surface_view(data, True, FRAMES, switch) == surface_view(control, False, FRAMES, switch),
                  f"{name} surface draw, conditions or command changed")
            if glass:
                glass_control(pose, off, data, control)
            else:
                surface_sources(command, pose)
                draw = control["taa"]["lumen_evidence"]["draw_submissions"]
                check(pose["state"] == "recorded" and off["state"] == "no_surface_cache_or_gi"
                      and off["submissions"]["surface_cache"] == "disabled"
                      and off["submissions"]["radiosity"] != "submitted"
                      and draw["passes"]["surface_cache"]["requested"] is False
                      and all(draw[k] is True for k in ("trace_scene_attached", "trace_camera_supported", "trace_scene_live")),
                      f"{name} missing live surface-cache contrast")
                pose["surface_control"] = dict(state=off["state"], surface_cache="disabled",
                                               scene_frame=off["scene_frame"], gi_traced_frames=FRAMES)
        poses.append(pose)
    check(poses, "Undeclared light-check pose")
    return dict(mode="light", commit=run["commit"], exe_sha256=run.get("exe_sha256"), observations=poses,
                surface_classes=dict(surface_summary(poses), paired=against is not None and not glass))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path, help="Matched clip, real-time path, or fixed-light control without cards or glass reprojection")
    parser.add_argument("--earlier", type=Path, nargs=2, metavar=("LOW", "MID"),
                        help="Earlier fixed reference windows for the same path, with --against")
    parser.add_argument("--require-convergence", action="store_true",
                        help="Require a smaller whole-frame mean absolute luminance change over matching "
                             "fixed-ratio reference windows and a matched real-time control")
    parser.add_argument("--probe-arms", type=Path, nargs=2, metavar=("SPATIAL", "GUIDED"),
                        help="Add spatial-only and guided-only controls to ADAPTIVE --against FIXED")
    parser.add_argument("--require", choices=TASKS, action="append", default=[],
                        help="Require each draw. P-L07, P-L09, P-L11, P-L12, P-L13, P-L15 and P-L19 need their matched clip pair, "
                             "P-L16 needs all four probe arms, P-L18 paired closed slabs "
                             "and P-L08 class coverage across paired poses")
    args = parser.parse_args(argv)
    try:
        report = verify(args.report, args.against, args.earlier, probe_arms=args.probe_arms,
                        require_lite="P-L11" in args.require, require_convergence=args.require_convergence)
        for pose in report["observations"]:
            pose["measured"] = [k for k, v in pose["tasks"].items() if v["state"] == "measured"]
        print(json.dumps(report, indent=2, allow_nan=False))
        if args.require_convergence and (report.get("mode") != "path_trace" or not report["observations"]
                or any(p["convergence"]["state"] != "decreasing" for p in report["observations"])):
            return 1
        required = set(args.require)
        if "P-L18" in required and (not report["observations"] or any(
                "glass_control" not in p for p in report["observations"])):
            return 1
        if "P-L15" in required:
            pairs = report.get("comparison")
            if report.get("mode") != "clip" or not pairs or any(
                    row["switch"] != "gi-contact" or row["contact_pixels"]["state"] != "observed"
                    or not row["contact_pixels"]["sampled"]
                    or row["contact_pixels"]["measured_frames"] != row["contact_pixels"]["frames"]
                    for row in pairs):
                return 1
            # The disabled arm has no correction of its own, even when supplied first.
            required.remove("P-L15")
            if not required:
                return 0
        for task, field in (("P-L07", "multiview_pair"), ("P-L08", "surface_classes"), ("P-L09", "card_direct_pair"),
                            ("P-L11", "lite_pair"), ("P-L16", "probe_pair"),
                            ("P-L12", "gather_pair"), ("P-L13", "radiance_pair"), ("P-L19", "reflection_pair")):
            if task in required:
                summary = report.get(field, {})
                if summary.get("paired") is not True or summary.get("state") != "measured":
                    return 1
                required.remove(task)
                if not required:
                    return 0
        return int(any(not p["measured"] or required - set(p["measured"])
                       for p in report["observations"]))
    except (OSError, EOFError, ValueError, KeyError, TypeError, OverflowError, AttributeError, IndexError, ImportError) as exc:
        print(f"Invalid Lumen receipt: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

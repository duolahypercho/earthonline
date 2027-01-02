"""Single-draw measurements of the outgoing indirect bank on native Lumen cards."""
from collections import Counter
import hashlib
import json
import math
import statistics

KEY = "lighting/radiosity.filter"
MULTIVIEW = "lighting/cards.multiview"
DIRECT = "lighting/cards.shared_lights"
CONTROLS = {DIRECT:"shared_lights", MULTIVIEW:"multiview"}
SETTINGS = (KEY, *CONTROLS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layer(root, info, args, flags):
    """Normalize a frozen settings file only after verifying every other setting."""
    if "--settings-layer" not in args:
        require("layer" not in info, "Undeclared clip settings layer")
        return
    meta = info["layer"]
    require(args.count("--settings-layer") == 1 and meta["path"] == "capture/settings-layer.json",
            "Expected one frozen clip layer")
    blob = (root / meta["path"]).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == meta["sha256"], "Changed clip settings layer")
    doc = json.loads(blob)
    require(doc["schema"] == "eo-scoped-settings/1", "Unknown clip layer")
    world = doc["at"].get("world", {})
    for key in SETTINGS:
        if key in world:
            n = world.pop(key)
            require(type(n) in (int, float) and n in (0, 1), "Compare explicit control endpoints")
            flags[key] = bool(n)
    args[args.index("--settings-layer") + 1] = json.dumps(doc, sort_keys=True)


def vector(v):
    return isinstance(v, list) and len(v) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in v)


def attach(out, row, requested):
    cache = row["lumen_evidence"].get("surface_cache", {})
    radio = cache.get("radiosity", {})
    taps = radio.get("probes")
    if taps is None:
        require(requested is None or out["state"] != "recorded", "Missing observed radiosity probes")
        return
    strength = radio["filter"]["effective"]
    require(out["submissions"]["radiosity"] == "submitted" and taps["frame"] == cache["frames"]
            and taps["probe"] == [2, 2] and type(strength) in (float, int) and 0 <= strength <= 1
            and (requested is None or (strength == int(requested) and radio["filter"]["fallback"] is None)),
            "Stale or mismatched radiosity control")
    seen = set()
    for t in taps["samples"]:
        require(type(t["page"]) is int and 0 <= t["page"] < cache["cards"] and t["page"] not in seen
                and vector(t["position_m"]) and vector(t["direct"]) and vector(t["indirect"])
                and t["history"] in ("uncached", "retained", "capture_changed", "ray_changed")
                and type(t["integrated"]) is bool, "Invalid or duplicate probe")
        seen.add(t["page"])
        if t["history"] == "retained":
            require(strength > 0 and t["changes"] == 0 and "rt_key" in t["source"]["source"]
                    and not radio["counts"]["filter_changed"], "Stale or moving radiosity history")
    out["card_probes"] = dict(strength=strength, **taps)


def luma(rgb):
    return sum(a * b for a, b in zip(rgb, (.2126, .7152, .0722)))


def observed(row):
    values = {}
    for t in row.get("card_probes", {}).get("samples", []):
        if not t["integrated"]:
            continue
        src = t["source"]
        fixed = "rt_key" in src["source"]
        # A reused physical slot alone cannot identify a surface.
        key = (fixed, json.dumps(src, sort_keys=True), t["face"], t["geometry"], t["material"],
               t["primitive"], t["flags"], t["normal"], tuple(t["position_m"]), t["depth"])
        values[key] = t if key not in values else None
    return {k:v for k, v in values.items() if v is not None}


def verify_controls(row, flags):
    for key, name in CONTROLS.items():
        if key in flags and row["state"] == "recorded":
            settings = row["card_settings"]
            require(settings[name] is flags[key] and settings["fallback"] is None, "Wrong card capture control")


def capture_work(row):
    """The raster path replaces fresh primary rays. The page update budget must stay fixed."""
    tasks = row["tasks"]
    vis = tasks["P-L06"]["counters"]
    v, life = vis["visibility"], vis["lifecycle"]
    x = tasks["P-L07"]["counters"]
    coverage = tasks["P-L08"]["counters"]["coverage"]
    reused, fresh = life.get("reused_pages"), life.get("recaptured_pages")
    if reused is not None and fresh is not None:
        require(all(type(n) is int and n >= 0 for n in (reused, fresh)) and reused + fresh == x["pages"],
                "Invalid page update budget")
    return dict(pages=x["pages"], reused_pages=reused, recaptured_pages=fresh,
                reused_texels=v["reused_texels"], updated_texels=v["retraced_texels"] + x["multiview"]["raster_hits"],
                moving_queries=v["moving_queries"], moving_overlaps=v["moving_overlaps"],
                valid=x["valid"], invalid=x.get("invalid"), outside=x.get("outside"),
                captured={k: c["captured_texels"] for k, c in coverage.items()})


def static_taps(row):
    """Index static samples by verified owner and projection. Null projections cannot establish parity."""
    from .radiosity_response import indexed
    from .lumen_receipts import count, number
    probes = row.get("card_probes", {})
    rays = indexed(row)
    taps = {}
    for key, tap in rays.items():
        if "reason" in tap:
            continue
        owner = tap["source"]["source"]["rt_key"]
        require(isinstance(owner, str) and owner and number(tap["depth"]) and 0 <= tap["depth"] <= 1
                and all(count(tap[k]) for k in ("primitive", "geometry", "material", "normal", "flags")),
                "Invalid multiview probe")
        taps[key] = tap
    sampled = probes.get("samples", []) + probes.get("rejected", [])
    pages = row["tasks"]["P-L07"]["counters"]["pages"]
    complete = (len(sampled) == pages and all(count(t["page"]) and t["page"] < pages for t in sampled)
                and len(rays) == sum(t.get("projection") is not None for t in sampled))
    return taps, rays.keys(), complete


def multiview_frame(a, b, enabled):
    """Separate evidence of a raster first hit from confirmation by the ordinary ray path."""
    on, off = (a, b) if enabled else (b, a)
    verify_controls(on, {MULTIVIEW: True})
    verify_controls(off, {MULTIVIEW: False})
    require(on["card_settings"]["shared_lights"] is off["card_settings"]["shared_lights"],
            "Unmatched card lighting mode")
    x, y = (r["tasks"]["P-L07"]["counters"] for r in (on, off))
    m = x["multiview"]
    fields = ("raster_hits", "confirmed_hits", "retained_raster_hits", "retained_confirmed_hits")
    require(y["source"]["active"] is False and not any(y["multiview"].get(k) for k in fields)
            and not y["multiview"]["covered_texels"], "Disabled multiview path still owns a page")
    alignment = capture_alignment(on, off)
    gaps = alignment["gaps"]
    if not all(k in d["multiview"] for k in fields for d in (x, y)):
        gaps.append("missing_provenance")
    raster = m["raster_hits"] + m.get("retained_raster_hits", 0)
    confirmed = m["confirmed_hits"] + m.get("retained_confirmed_hits", 0)
    state = "partial" if gaps else "measured" if raster else "confirmed_only" if confirmed else "fallback"
    return dict(state=state, raster=raster, confirmed=confirmed, source=x["source"], **alignment)


def lamp_pairs(pairs, gaps):
    """Check the selected visibility segments, including fallbacks, on matched physical hits."""
    from .lumen_receipts import count, number
    routes = Counter()
    vehicles, outside = {}, []
    failures = set()

    def rays(tap):
        items = tap.get("lamp_rays")
        if items is None:
            failures.add("missing_lamp_rays")
            return {}
        require(isinstance(items, list), "Invalid card lamp sample")
        result = {}
        for item in items:
            role, actor = item["role"], item["vehicle"]
            require(role in ("key", "fill", "residual") and role not in result
                    and count(item["kind"]) and (actor is None or (
                        count(actor) and actor < 2**64 and item["kind"] in (1, 7)))
                    and item["route"] in ("shared", "point", "sequential")
                    and vector(item["position_m"]) and vector(item["selected_rgb"])
                    and max(item["selected_rgb"]) > 0 and number(item["end_m"])
                    and isinstance(item["clip"], list) and len(item["clip"]) == 4
                    and all(map(number, item["clip"])) and any(item["clip"])
                    and type(item["visible"]) is bool, "Invalid selected card lamp")
            result[role] = item
        return result

    for tap, ordinary in pairs:
        left, right = rays(tap), rays(ordinary)
        if left.keys() != right.keys():
            failures.add("lamp_selection")
        for role in sorted(left.keys() & right.keys()):
            a, b = left[role], right[role]
            route = a["route"]
            if b["route"] != ("sequential" if route == "sequential" else "point"):
                failures.add("lamp_route")
                continue
            if any(a[k] != b[k] for k in ("kind", "vehicle", "position_m", "clip", "end_m",
                                           "selected_rgb", "visible")):
                failures.add("lamp_visibility")
                continue
            routes[route] += 1
            # The native short-segment branch returns one without tracing.
            # An unbound moving surface cannot establish hit identity.
            actor = tap["source"].get("actor") or {}
            fixed = tap.get("projection") is not None and "rt_key" in tap["source"]["source"]
            if a["end_m"] <= .005:
                routes["short"] += 1
            elif not (fixed or (actor.get("kind") in ("walker", "vehicle") and count(actor.get("id")))):
                routes["unidentified"] += 1
            elif route == "shared":
                routes["traced_shared"] += 1
                item = dict(page=tap["page"], control_page=ordinary["page"], role=role,
                            kind=a["kind"], vehicle=a["vehicle"], position_m=a["position_m"],
                            clip=a["clip"], visible=a["visible"], hit_m=tap["position_m"],
                            geometry=tap["geometry"], primitive=tap["primitive"])
                x, y, _, w = a["clip"]
                if w < 0 or abs(x) > w or abs(y) > w:
                    outside.append(item)
                if a["vehicle"] is not None:
                    source = a["vehicle"], a["kind"]
                    old = vehicles.get(source)
                    if old and item["position_m"] != old["position_m"]:
                        failures.add("conflicting_lamp_positions")
                    if not old or (not old["visible"] and item["visible"]):
                        vehicles[source] = item
    gaps.extend(sorted(failures))
    return dict(routes=dict(routes), vehicle_sources=list(vehicles.values()),
                outside=len(outside), outside_visible=sum(t["visible"] for t in outside),
                outside_example=next((t for t in outside if t["visible"]), None))


def capture_alignment(on, off, *, direct=False):
    """Both capture controls need equal budgets and the same projected surfaces."""
    work = [capture_work(r) for r in (on, off)]
    gaps = [k for k, value in work[0].items() if value is None or value != work[1][k]]
    probes = [r.get("card_probes", {}) for r in (on, off)]
    if not all(probes):
        gaps.append("missing_probes")
    elif any(probes[0][k] != probes[1][k] for k in ("frame", "strength")):
        gaps.append("probe_controls")
    left, left_rays, complete = static_taps(on)
    right, right_rays, full = static_taps(off)
    if not (complete and full):
        gaps.append("incomplete_or_ambiguous_probes")
    if (not left or left.keys() != right.keys() or left_rays != right_rays
            or len(left) > work[0]["captured"]["static"] or len(right) > work[1]["captured"]["static"]):
        gaps.append("static_coverage")
    attributes = ("geometry", "material", "primitive", "flags", "normal", "position_m", "depth")
    common = left.keys() & right.keys()
    pairs = [(left[k], right[k]) for k in sorted(common) if all(left[k][f] == right[k][f] for f in attributes)]
    if len(pairs) != len(common):
        gaps.append("surface_changed")
    static_count = len(pairs)
    if direct:
        # Only the light cursor changes. Check rejected rays and unprojected
        # receivers too, without treating a slot as a persistent actor ID.
        def other(taps):
            return {t["page"]: t for t in taps.get("samples", []) if t.get("projection") is None}

        a, b = map(other, probes)
        if a.keys() != b.keys():
            gaps.append("unprojected_coverage")
        for page in sorted(a.keys() & b.keys()):
            if all(a[page][k] == b[page][k] for k in (*attributes, "source", "face")):
                pairs.append((a[page], b[page]))
            elif "unprojected_surface" not in gaps:
                gaps.append("unprojected_surface")
        rejected = [{t["page"]: t for t in p.get("rejected", [])} for p in probes]
        if rejected[0] != rejected[1]:
            gaps.append("rejected_rays")
    errors = [max(abs(i-j) for i, j in zip(t["direct"], u["direct"])) for t, u in pairs]
    if any(errors):
        gaps.append("direct_rgb")
    details = dict(lamps=lamp_pairs(pairs, gaps)) if direct else {}
    return dict(**details, gaps=gaps, workload=work, projected_pages=[len(left_rays), len(right_rays)],
                sampled_static=[len(left), len(right)], paired_static=static_count, paired_samples=len(pairs),
                different_rgb=sum(bool(e) for e in errors), max_absolute_rgb=max(errors, default=None))


def multiview_summary(comparisons):
    frames = [row for clip in comparisons for row in clip["card_capture"]["frames"]]
    states = [row["state"] for row in frames]
    reasons = Counter(reason for row in frames for reason in row.get("multiview", {}).get("gaps", ["unavailable"]))
    recorded = [row["multiview"] for row in frames if "multiview" in row]
    raster = sum(row["raster"] > 0 for row in recorded)
    confirmed = sum(not row["raster"] and row["confirmed"] > 0 for row in recorded)
    if not raster:
        reasons["no_raster_first_hit"] = 1
    return dict(paired=True, state="partial" if reasons else "measured",
                frames=len(states), raster_frames=raster, confirmation_only_frames=confirmed,
                fallback_frames=len(recorded)-raster-confirmed, gap_counts=dict(reasons),
                incomplete_frames=states.count("partial") + states.count("unavailable"),
                scope="Requires at least one fresh or retained raster-only intersection, equal budgets and "
                      "coverage across all draws. RGB and identity compare only fixed static taps with known "
                      "projections. Hit provenance is aggregate and cannot identify individual taps or pixels.")


def direct_frame(a, b, enabled):
    """Compare the tile cursor to the point cursor on the same submitted card draw."""
    on, off = (a, b) if enabled else (b, a)
    for row, shared in ((on, True), (off, False)):
        verify_controls(row, {DIRECT: shared})
    require(on["card_settings"]["multiview"] is off["card_settings"]["multiview"],
            "Unmatched card capture mode")
    alignment = capture_alignment(on, off, direct=True)
    gaps = alignment["gaps"]
    x, y = (r["tasks"]["P-L07"]["counters"] for r in (on, off))
    if x["multiview"] != y["multiview"] or x["source"]["active"] != y["source"]["active"]:
        gaps.append("capture_route")
    if on["uv"] != off["uv"]:
        gaps.append("light_coordinates")
    tile, point = (r["tasks"]["P-L09"]["counters"] for r in (on, off))
    require(not (tile["stale_words"] or point["stale_words"]
                 or point["prepared_words"] or point["binned_tiles"] or point["shared_word_reads"]),
            "Stale or shared control words")
    shared = tile["shared_word_reads"]
    fallback, reference = tile["point_word_reads"], point["point_word_reads"]
    # lc_tile_word counts exactly one route per grid word. Tile preparation,
    # the diagnostic comparison read and sequential lights are outside both.
    if shared + fallback != reference:
        gaps.append("word_requests")
    if not reference:
        gaps.append("no_point_reads")
    if not shared:
        gaps.append("no_shared_reads")
    state = "measured" if not gaps else "fallback" if not shared else "partial"
    return dict(state=state,
                shared_reads=shared, point_fallback_reads=fallback, reference_reads=reference,
                unbinned_tiles=tile["unbinned_tiles"], stale_words=tile["stale_words"], **alignment)


def moving_lamps(comparisons):
    """One persistent vehicle and lens kind must change world position within a clip."""
    total = visible = 0
    example = None
    for i, clip in enumerate(comparisons):
        seen = {}
        for row in clip["card_capture"]["frames"]:
            if row.get("state") != "measured":
                continue
            for lamp in row["direct"]["lamps"]["vehicle_sources"]:
                key = lamp["vehicle"], lamp["kind"]
                current = dict(frame=row["frame"], **lamp)
                earlier = seen.get(key)
                if earlier is not None and earlier["position_m"] != current["position_m"]:
                    require(earlier["frame"] < current["frame"], "Out of order lamp observations")
                    total += 1
                    if current["visible"] or earlier["visible"]:
                        visible += 1
                        if not example:
                            example = dict(clip_index=i, before=earlier, after=current)
                seen[key] = current
    if total:
        return dict(matched_moves=total, visible_at_either_end=visible, example=example)


def direct_summary(comparisons):
    frames = [row for clip in comparisons for row in clip["card_capture"]["frames"]]
    recorded = [row["direct"] for row in frames if "direct" in row]
    reasons = Counter(reason for row in recorded for reason in row["gaps"])
    if len(recorded) != len(frames) or not recorded:
        reasons["unavailable"] = max(1, len(frames) - len(recorded))
    totals = {k: sum(row[k] for row in recorded) for k in (
        "shared_reads", "point_fallback_reads", "reference_reads", "unbinned_tiles",
        "stale_words", "paired_samples", "different_rgb")}
    measured = [(i, r) for i, clip in enumerate(comparisons) for r in clip["card_capture"]["frames"]
                if r.get("state") == "measured"]
    moving = moving_lamps(comparisons)
    offscreen = None
    outside = sum(r["direct"]["lamps"]["outside"] for _, r in measured)
    if outside:
        examples = (dict(clip_index=i, frame=r["frame"], **example) for i, r in measured
                    if (example := r["direct"]["lamps"]["outside_example"]))
        offscreen = dict(matched_rays=outside, example=next(examples, None),
                         visible=sum(r["direct"]["lamps"]["outside_visible"] for _, r in measured))
    if not moving or not moving["visible_at_either_end"]:
        reasons["no_visible_moving_lamp"] = 1
    if not offscreen or not offscreen["visible"]:
        reasons["no_visible_offscreen_lamp"] = 1
    return dict(paired=True, state="partial" if reasons else "measured", frames=len(frames),
                fallback_frames=sum(row["state"] == "fallback" for row in recorded),
                incomplete_frames=sum(row["state"] != "measured" for row in frames),
                gap_counts=dict(reasons), **totals,
                moving_light_visibility=moving, offscreen_light_visibility=offscreen,
                scope="One observed tap per page. Shared grid words only for visibility credit. "
                      "Lens outside the image or behind the eye, independent of receiver projection. "
                      "Vehicle movement uses the same actor and lens kind within one clip. "
                      "Each hit matches its point control, and can differ across ticks. "
                      "Residual rays show selected segment visibility, not a single lamp's energy.")


def compare_capture(series, reference, *, multiview=None, direct=None):
    """Separate a matched page budget from matched surfaces and point irradiance."""
    require(len(series) == len(reference), "Unmatched card frames")
    views = []
    for a, b in zip(series, reference):
        require(a["view"] == b["view"] and a["frame"] == b["frame"], "Different card cameras")
        if a["state"] != "recorded" or b["state"] != "recorded":
            views.append(dict(frame=a["frame"], state="unavailable"))
            continue
        x, y = (r["tasks"]["P-L07"]["counters"] for r in (a, b))
        left, right = observed(a), observed(b)
        diffs = [abs(luma(left[k]["direct"]) - luma(right[k]["direct"])) for k in left.keys() & right.keys()]
        views.append(dict(frame=a["frame"], state="matched" if x["pages"] == y["pages"] else "page_count_changed",
                          pages=[x["pages"], y["pages"]], valid_texels=[x["valid"], y["valid"]],
                          dispatches=[x["multiview"], y["multiview"]],
                          lights=[r["tasks"]["P-L09"]["counters"] for r in (a, b)],
                          sampled_surfaces=[len(left),len(right)], paired=len(diffs),
                          max_absolute_direct=max(diffs, default=None), different=sum(d != 0 for d in diffs)))
        if multiview is not None:
            gate = multiview_frame(a, b, multiview)
            views[-1].update(state=gate["state"], multiview=gate)
        if direct is not None:
            gate = direct_frame(a, b, direct)
            views[-1].update(state=gate["state"], direct=gate)
    return dict(frames=views, scope="Equal page counts do not establish equal content. "
                "Direct comparison requires the same captured surface and pose.")


def compare(series, reference):
    """Use only identical receivers in both recordings, and separate light changes from steady holds."""
    require(len(series) == len(reference), "Unmatched radiosity captures")
    steady, changes, pending, previous, last_seen = [], [], {}, {}, {}
    classes = {k: [] for k in ("static", "dynamic", "returned")}
    refused = 0
    groups = {}

    def flush(group):
        if len(group) >= 3:
            steady.append(dict(start=group[0][0], end=group[-1][0],
                               variance=statistics.pvariance(x for _, x, _ in group),
                               reference_variance=statistics.pvariance(x for _, _, x in group)))
    for a, b in zip(series, reference):
        frame = a["frame"]
        require(frame == b["frame"] and a["view"] == b["view"], "Different card cameras")
        left, right = observed(a), observed(b)
        current = {}
        held = set()
        for key in left.keys() & right.keys():
            x, y = left[key], right[key]
            if x["direct"] != y["direct"]:
                continue
            active, control = luma(x["indirect"]), luma(y["indirect"])
            old = previous.get(key)
            classes["static" if key[0] else "dynamic"].append(abs(active-control))
            if not old and key in last_seen:
                classes["returned"].append(abs(active-control))
            if key[0] and old:
                # A changing source cannot legally integrate the old estimate.
                if old[0] != x["direct"]:
                    require(x["history"] != "retained", "Changed light retained its history")
                    pending.pop(key, None)
                    if control != old[2]:
                        changes.append(dict(frame=frame, page=x["page"], reference_delta=control-old[2],
                                            delta=active-old[1], response_ticks=None))
                        pending[key] = (changes[-1], old[1])
                elif old[3] == a["view"]["time_of_day"] and old[4] == a["view"]["camera"]:
                    groups.setdefault(key, [(old[5], old[1], old[2])]).append((frame, active, control))
                    held.add(key)
                if key in pending:
                    event, baseline = pending[key]
                    if (active-baseline) * event["reference_delta"] > 0:
                        event["response_ticks"] = frame - event["frame"]
                        pending.pop(key)
            current[key] = (x["direct"], active, control, a["view"]["time_of_day"], a["view"]["camera"], frame)
            last_seen[key] = frame
        refused += len(left.keys() | right.keys()) - len(current)
        for key in groups.keys() - held:
            flush(groups.pop(key))
        for key in pending.keys() - current.keys():
            pending.pop(key)
        previous = current
    for group in groups.values():
        flush(group)
    return dict(classes={k:dict(count=len(v), mean_absolute=statistics.fmean(v) if v else None)
                         for k, v in classes.items()}, rejected=refused, steady=steady, light_changes=changes,
                scope="Equal source, pose, surface and direct lighting. Returned means absent from paired samples "
                      "then present again. Response is the first observed same-direction change relative to the "
                      "unfiltered control in simulation ticks. Null indicates no observed response during the hold.")

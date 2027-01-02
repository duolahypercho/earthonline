"""Verify native virtual card page reuse, independently of visual approval.

python3 -m tools.earth_perf.card_receipts ENABLED [--against DISABLED] [--repeat ENABLED]
Use a full private editor, moving clip or regional crossing report per input.
"""
import argparse
import json
from pathlib import Path
import sys

from . import editor_proof, light_receipts as light, lumen_receipts as lumen
from .lumen_receipts import check, count, counts, read


SWITCHES = ("--no-lumen-surface-cache", "--lumen-surface-cache")
EDITS = ("03-baseline", "04-light", "05-object", "05b-removed", "04c-light-off")
REGIONS = ("region", "region-across", "region-return")


def requested(args):
    # The native parser applies group switches in order, then any later override.
    controls = [a for a in args if a in (*SWITCHES, "--lumen", "--no-lumen")]
    check(controls and sum(k in SWITCHES for k in controls) <= 1, "Missing or duplicate surface-cache control")
    return controls[-1] in ("--lumen", SWITCHES[1])


def page_sample(cache, counters):
    """Join page scheduling to actual intersections in an already validated draw."""
    life = cache["lifecycle"]
    v, gpu = life["visibility"], counters["visibility"]
    if "total_reused_pages" not in v:
        return dict(state="unknown", reason="Missing page lifecycle counters")
    reused, captured, static, total, fresh, synced = counts(v,
        "reused_pages recaptured_pages static_pages total_reused_pages total_recaptured_pages reused_after_sync")
    atlas, invalidations = counts(life, "atlas invalidations")
    pages, side, generation, tick = counts(cache, "cards side_texels generation frames")
    hits, traced, moving, overlaps = counts(gpu, "reused_texels retraced_texels moving_queries moving_overlaps")
    check(pages and side == 16 and tick and reused + captured == pages and reused <= static <= pages
          and total >= max(reused, synced) and fresh >= captured
          and life["reuse_across_builds"] is (synced > 0), "Inconsistent card page accounting")
    check(type(v["supported"]) is bool and type(v["active"]) is bool
          and (v["active"] is True and v["supported"] and v["fallback"] is None
               or not v["active"] and v["fallback"] and not reused)
          and hits <= reused * side**2 and overlaps <= moving
          and hits + traced + counters["multiview"]["raster_hits"] == pages * side**2,
          "Unsupported or unaccounted card reuse")
    state = "demonstrated" if hits else "fallback" if v["supported"] else "unsupported"
    shared, point, stale = counts(counters["direct_lighting"], "shared_word_reads point_word_reads stale_words")
    check(not stale, "Stale direct lighting on retained cards")
    capacity = cache.get("page_budget", {}).get("capacity")
    if capacity is not None:
        check(count(capacity) and pages <= capacity and total + fresh <= tick * capacity, "Exceeded card capacity")
    return dict(state=state, reason=None if hits else v["fallback"] or "No retained intersections on this draw",
                atlas=atlas, generation=generation, invalidations=invalidations, capture=tick, capacity=capacity,
                reused_pages=reused, recaptured_pages=captured, reused_texels=hits, retraced_texels=traced,
                moving_overlaps=overlaps, moving_queries=moving,
                direct_words=dict(reads=shared+point, stale=stale, state="checked" if shared+point else "unknown"),
                total_reused=total, total_recaptured=fresh, reused_after_sync=synced)


def link_pages(previous, current):
    """Cumulative deltas describe a whole interval. Only the saved draw has GPU texel counts."""
    if "atlas" not in current or not previous or "atlas" not in previous:
        return
    if current["atlas"] != previous["atlas"]:
        check(not current["reused_pages"] or current["capture"] > 1, "New atlas inherited first-frame reuse")
        current["interval"] = dict(state="unknown", reason="Atlas replaced between samples")
        return
    delta = {k: current[k] - previous[k] for k in
             ("capture", "generation", "invalidations", "total_reused", "total_recaptured", "reused_after_sync")}
    check(min(delta.values()) >= 0 and delta["capture"] > 0
          and delta["total_reused"] >= max(current["reused_pages"], delta["reused_after_sync"])
          and delta["total_recaptured"] >= current["recaptured_pages"]
          and (delta["capture"] > 1 or (delta["total_reused"] == current["reused_pages"]
               and delta["total_recaptured"] == current["recaptured_pages"])), "Stale or mixed card page interval")
    if current["capacity"] is not None:
        check(current["capacity"] == previous["capacity"] and delta["total_reused"] + delta["total_recaptured"]
              <= delta["capture"] * current["capacity"], "Exceeded page capacity between samples")
    current["interval"] = delta


def editor_series(folder, enabled):
    trace, events = read(folder / "editor.json"), read(folder / "editor-events.json")
    editor_proof.check_events(trace, dict(events=events, gap=False))
    edits = [row for row in trace if "change" in row]
    ids = [row["change"] for row in edits]
    check(ids and ids == sorted(set(ids)) == [e["id"] for e in events], "Incomplete editor event stream")
    session = edits[0]["revision"].rsplit("-", 1)[0]
    changes = {}
    for row in edits:
        change = row["change"]
        check(count(change) and row["revision"] == f"{session}-{change}" and count(row["presented_frame"]),
              "Mixed editor sessions or revision")
        changes[change] = row

    signature, results, cursor = [], [], 0
    fields = (None, "light.inspection", "object.inspection", "object.inspection", "light.inspection")
    for index, (name, field) in enumerate(zip(EDITS, fields)):
        doc = read(folder / (name + ".lumen.json"))
        proof = lumen.editor(doc)
        sample = doc["sample"]
        version = sample["revision"]
        panel = changes.get(version)
        check(panel and panel["revision"] == doc["revision"] and panel["applied"] == {"panel": "Lumen coverage"}
              and version > cursor and panel["presented_frame"] <= doc["presented_frame"],
              "Unpaired card coverage event")
        if results:
            check(results[-1]["survey"] < panel["presented_frame"], "Out-of-order card survey")
        scene = [e for e in edits if cursor < e["change"] < version
                 and {"light.inspection", "object.inspection"}.intersection(e["applied"])]
        check(len(scene) == int(bool(field)), "Unexpected staged object or lamp")
        if field:
            edit = scene[0]
            value = edit["applied"].get(field)
            check(set(edit["applied"]) == {field} and edit["actor"] == panel["actor"]
                  and results[-1]["survey"] < edit["presented_frame"] < panel["presented_frame"]
                  and (value is None if index >= 3 else isinstance(value, dict) and light.xyz(value["position"])),
                  "Unmatched staged edit, actor or frame")
            if index == 1:
                check(value["candela"] > 0 and value["range"] > 0, "Missing staged light")
            if index == 2:
                check(value["asset"], "Missing staged asset")
        camera = doc["camera"]
        check(light.xyz(camera["eye_m"]) and light.xyz(camera["forward"]) and 0 < camera["fov_y_deg"] < 180
              and (not signature or camera == signature[0][0]), "Moved editor camera")
        signature.append((camera, [e["applied"] for e in edits if cursor < e["change"] <= version]))
        cursor = version
        render = doc["renderer"]["earth_status"]["rendering"]
        route, gpu = render["lumen"]["surface_cache"], render["gpu_passes"]
        check(route["requested"] is enabled, "Editor applied another surface-cache setting")
        if proof["state"] == "recorded":
            check(enabled and route["active"] is True and route["supported"] is True
                  and sample["regional"] is False and sample["frame"] >= panel["presented_frame"],
                  "Stale or disabled editor capture")
            result = page_sample(sample["cards"], sample["counters"])
            result["frame"] = sample["frame"]
        elif not enabled:
            check(route["active"] is False and gpu["lumen_surface_cache"] is False
                  and route["submitted_frames"] in (None, 0), "Disabled editor retained a card submission")
            confirmed = (route["supported"] is True and gpu["rt_gi"] is True and route["reason"] == "not requested"
                         and sample["state"] == "unavailable" and sample["reason"] == "no surface cache or gi")
            result = dict(state="disabled" if confirmed else "unknown", reason=sample["reason"])
        else:
            result = dict(state="unsupported" if route["supported"] is False else "unknown", reason=sample["reason"])
        link_pages(results[-1] if results else None, result)
        results.append(dict(name=name, revision=doc["revision"], survey=doc["presented_frame"], **result))
    return signature, results


def motion_series(folder, info, enabled):
    specs, vsm, (commit, _, _) = light.clip_plan(folder)
    grid = lumen.clip_grid(folder, info)
    check(info.get("lumen_clip_evidence") is True, "No native clip lighting evidence")
    signature, results = [], []
    for spec in specs:
        clip = read(folder / (spec["name"] + ".json"))
        walk = bool(spec.get("player"))
        step = light.clip_sequence(spec, clip, commit, vsm, walking=walk)
        args = clip["command_line"]
        # Native defaults precede the explicit release arguments. Only the
        # pinned camera, layer and output paths change between proof roots.
        actual = args[args.index("--clip"):]
        if "--out" in actual:
            check(actual[-2] == "--out", "Unexpected clip output options")
            actual = actual[:-2]
        planned = info["args"][info["args"].index("--clip"):]
        for key in ("--clip", "--settings-layer"):
            if key in planned:
                check(actual.count(key) == planned.count(key) == 1, "Unexpected clip or layer")
                actual[actual.index(key)+1] = planned[planned.index(key)+1]
        check(actual == planned, "Recorded clip arguments differ from the native command")
        check(requested(args) is enabled and all(light.flag(args, k) for k in
              ("devlogs", "scene-light-capture", "light-samples", "rt-gi")), "Wrong captured lighting route")
        signature.append([clip.get(k) for k in ("width", "height", "weather", "world_time_s", "day_of_year",
                                                "rail_time_s", "sun_clock", "sky_state_input")])
        prior, prior_view, prior_serial = None, None, None
        for i, row in enumerate(clip["frames"]):
            tick = i * step
            view = light.clip_frame(folder, spec, clip, row, i, tick, walking=walk)
            view.pop("sha256")
            if walk:
                view["player"] = {key: row["player"][key] for key in ("mode", "body", "feet", "step")}
            signature.append(view)
            samples = row["light_samples"]
            serial = samples["frame"]
            lumen.check_grid(samples["uv"], grid)
            check(count(serial) and (not i or serial == prior_serial + step), "Missing clip lighting frame")
            prior_serial = serial
            sample = row["lumen_evidence"]
            check(sample["shot_frame"] == tick and sample["regional"] is False, "Unpaired clip lighting")
            draw = sample["draw_submissions"]
            paths = lumen.clip_cards(row)["submissions"]
            route = draw["passes"]["surface_cache"]
            check(route["requested"] is enabled, "Wrong card submission request")
            if sample["status"] == "recorded":
                cache = sample["surface_cache"]
                check(enabled, "Disabled card pass submitted")
                result = page_sample(cache, cache["counters"])
            else:
                if not enabled:
                    check(paths["surface_cache"] == "disabled" and not route["pipeline_attached"]
                          and paths["radiosity"] != "submitted", "Disabled clip retained a card pass")
                live = all(draw[k] is True for k in ("trace_scene_attached", "trace_camera_supported", "trace_scene_live"))
                disabled = not enabled and live and sample["status"] == "no_surface_cache_or_gi"
                result = dict(state="disabled" if disabled else "unsupported" if not live else "fallback",
                              reason=sample["status"])
            link_pages(prior, result)
            result.update(name=view["file"], frame=tick, serial=serial,
                          moved=prior_view is not None and prior_view["camera"] != view["camera"])
            results.append(result)
            prior, prior_view = result, view
    return signature, results


def regional_series(folder, info, enabled):
    # Flight stops are real-time inputs. Match cell and package, not an exact
    # sub-cell camera or pixel. Never link an unverified regional map callback.
    signature, results, replies = [], [], {}
    for name in REGIONS:
        p = folder / (name + ".json")
        if not p.exists():
            return [], [dict(name=name, state="unknown", reason="Missing regional draw")]
        reply = replies[name] = read(p)
        render = reply["rendering"]
        gpu = render.get("regional_clusters_gpu") or {}
        if gpu.get("status") != "recorded":
            return [], [dict(name=name, state="unknown", reason=gpu.get("reason") or "Missing regional GPU copy")]
        light_info = render["planet"]["lighting"]
        card = light_info["card_history"]
        check(type(gpu.get("package_requested")) is bool, "Missing regional package request")
        signature.append((gpu["cell"], gpu["package_revision"]))
        if not enabled:
            check(card["ready"] is False and not any(card.get(k) is not None for k in
                  ("atlas", "previous_atlas", "first_capture", "last_capture")), "Disabled region retained card ownership")
        live = light_info["live"] is True and light_info["attached"] is True
        disabled = not enabled and live and card["fallback"] == "surface cache disabled"
        result = dict(name=name, revision=reply["revision"], frame=reply["presented_frame"],
                      state="disabled" if disabled else "fallback" if live else "unsupported",
                      reason=card["fallback"], cell=gpu["cell"], package=gpu["package_revision"])
        results.append(result)
    revisions = [r["revision"].rpartition("-") for r in results]
    check(len({r[0] for r in revisions}) == 1 and all(r[0] and r[2].isdecimal() for r in revisions),
          "Mixed regional sessions")
    report = lumen.regional_cards(folder, info, replies=replies)
    for result, observation in zip(results, report["observations"]):
        proof = observation["tasks"]["P-L06"]
        card = proof["counters"]
        if card["ready"]:
            supported = card["fallback"] != "shader requires a fresh visibility query"
            result.update(atlas=card["atlas"], first=card["first_capture"], last=card["last_capture"],
                          state="demonstrated" if proof["state"] == "measured" else "fallback" if supported else "unsupported",
                          reason=proof["scope"])
    return signature, results


def run(path, enabled):
    folder = Path(path)
    info = read(folder / "inputs.json")
    commit, = info["commits"].values()
    check(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Missing native release")
    args = info["args"]
    check(requested(args) is enabled and light.flag(args, "rt-gi") and light.flag(args, "devlogs")
          and (enabled or SWITCHES[0] in args), "Wrong cache control or missing live diagnostics")
    common = [arg for arg in args if arg not in SWITCHES]
    if info.get("editor_check") is True:
        check("--play" in args and light.flag(args, "smooth-time") is False, "Expected fixed native editor")
        mode, (views, rows) = "editor", editor_series(folder, enabled)
    elif info.get("region_crossing") is True:
        check("--play" in args and light.flag(args, "planet-lumen"), "Expected native regional GI")
        mode, (views, rows) = "regional", regional_series(folder, info, enabled)
    elif "--clip" in args:
        mode, (views, rows) = "motion", motion_series(folder, info, enabled)
        common[common.index("--clip")+1] = info["camera"]["sha256"]
    else:
        raise ValueError("Expected an editor, motion clip or regional crossing")
    if "--settings-layer" in common:
        layer = info.get("layer", {})
        check(layer.get("path") == "capture/settings-layer.json" and common.count("--settings-layer") == 1
              and light.digest((folder / layer["path"]).read_bytes()) == layer["sha256"], "Unpinned settings layer")
        common[common.index("--settings-layer")+1] = layer["sha256"]
    settings = folder / "settings.json"
    signature = (mode, dict(info, args=common, commits=commit), views,
                 light.digest(settings.read_bytes()) if settings.is_file() else None)
    valid = [row for row in rows if row["state"] == "demonstrated"]
    if not enabled:
        good = all(row["state"] == "disabled" for row in rows)
    elif mode == "motion":
        good = any(row["moved"] for row in valid) and any(row.get("recaptured_pages") for row in rows)
    elif mode == "editor":
        good = (rows[0] in valid and rows[1] in valid and rows[2] in valid
                and all(row.get("recaptured_pages") for row in rows[1:])
                and any(row.get("interval", {}).get("reused_after_sync", 0) for row in rows))
    else:
        good = len(valid) == len(REGIONS)
    states = {row["state"] for row in rows}
    if "unknown" in states:
        state = "unknown"
    elif "unsupported" in states:
        state = "unsupported"
    elif not good:
        state = "fallback"
    else:
        state = "demonstrated" if enabled else "disabled"
    result = dict(mode=mode, commit=commit, state=state, observations=rows)
    sampled = [r for r in rows if "reused_texels" in r]
    if sampled:
        result["saved_draws"] = {k: sum(r[k] for r in sampled) for k in
                                 ("reused_pages", "recaptured_pages", "reused_texels", "retraced_texels")}
        result["saved_draws"]["count"] = len(sampled)
    return signature, result


def verify(path, against=None, repeat=None):
    signature, result = run(path, True)
    for key, other, enabled in (("disabled", against, False), ("repeat", repeat, True)):
        if other is None:
            continue
        check(not Path(path).samefile(other), "Duplicated native report")
        reference, control = run(other, enabled)
        if signature[0] == "regional" and (not signature[2] or not reference[2]):
            # A failed GPU callback establishes no cell identity. Retain
            # its cause while refusing a matched claim for either side.
            check(signature[:2] == reference[:2] and signature[3] == reference[3], "Unmatched regional release")
        else:
            check(signature == reference, "Unmatched release, route, settings, edits or views")
        if key == "repeat" and result["mode"] == "editor":
            check(result["observations"][0]["revision"].rsplit("-", 1)[0]
                  != control["observations"][0]["revision"].rsplit("-", 1)[0], "Repeated editor session")
        result[key] = control
    result["paired"] = result.get("disabled", {}).get("state") == "disabled" and result["state"] == "demonstrated"
    result["scope"] = ("Regional receipts show page ownership by cell and package only. Other receipts measure "
                       "static intersection reuse on the sampled GPU draws. They cannot identify winning pixels, "
                       "prove lighting freshness on every slot or certify unsampled draws.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--repeat", type=Path)
    options = parser.parse_args(argv)
    try:
        result = verify(options.report, options.against, options.repeat)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        print(f"Invalid page evidence: {exc}", file=sys.stderr)
        return 2
    return 0 if (result["state"] == "demonstrated" and (not options.against or result["paired"])
                 and (not options.repeat or result["repeat"]["state"] == "demonstrated")) else 1


if __name__ == "__main__":
    raise SystemExit(main())

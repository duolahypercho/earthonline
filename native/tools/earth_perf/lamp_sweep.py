"""Private native many-light sweep, with recorded evidence only.

From native run python3 -B -m tools.earth_perf.lamp_sweep ON --against OFF.
Both editor plans specify sweep={"step":2,"spacing_m":0.25}. Instead of a
zero-based move step, offset_m may specify the translation from the lamp.
The scene supplies the occluder. The translation alone does not prove one.
"""
import argparse
import base64
import json
from pathlib import Path
import statistics
import struct

from . import editor_proof, lamp_series as series, light_receipts as light, lumen_receipts, release, sun_reuse
from .light_receipts import count, require

COUNTS = (1, 8, 32, 64)
SAMPLES = ("first", "later-1", "later-2", "later-3")


def coordinates(words):
    # The same GPU location can contain either sign of zero.
    return tuple(0 if w == 0x80000000 else w for w in words)


def point(point_m):
    return coordinates(struct.unpack("<3I", struct.pack("<3f", *point_m)))


def address(lamp):
    return point(lamp["position"]) + struct.unpack("<I", struct.pack("<f", lamp["range"]))


def layouts(plan):
    options = plan["sweep"]
    origin = plan["lamp"]["position"]
    target = (plan["steps"][options["step"]]["lamp_position"] if "step" in options else
              [a + b for a, b in zip(origin, options["offset_m"])])
    require(point(origin) != point(target), "Sweep needs a different second lamp position")
    spacing = options.get("spacing_m", .25)
    # Nested sets keep each light's id and horizontal offset as the count increases.
    grid = sorted((x*x + z*z, x, z) for x in range(-4, 5) for z in range(-4, 5))[:64]
    occupied = set()
    for label, (x, y, z) in (("origin", origin), ("translated", target)):
        lights = {}
        for i, (_, dx, dz) in enumerate(grid):
            position = [x + dx*spacing, y, z + dz*spacing]
            series.position(position)
            lights[f"light.{plan['id'][:42]}_s{i:02}"] = dict(plan["lamp"], position=position)
        positions = {point(l["position"]) for l in lights.values()}
        require(len(positions) == 64, "Collapsed lamp positions")
        # DI records positions, not editor IDs. A different ID at an old
        # position cannot establish that the translated grid was submitted.
        require(occupied.isdisjoint(positions), "Lamp layouts overlap at GPU precision")
        occupied.update(positions)
        yield label, lights


def validate(plan):
    options = plan["sweep"]
    require(isinstance(options, dict) and set(options) - {"spacing_m"} in ({"step"}, {"offset_m"})
            and series.number(options.get("spacing_m", .25), .01, 100), "Invalid lamp sweep")
    if "step" in options:
        step = options["step"]
        require(type(step) is int and 2 <= step < len(plan["steps"])-3, "Expected a lamp move index")
    else:
        series.position(options["offset_m"])
    list(layouts(plan))


def control(args):
    switches = {"--virtual-shadow-maps", "--no-virtual-shadow-maps"}
    require(sum(a in switches for a in args) == 1 and light.flag(args, "smooth-time") is False
            and "--settings-layer" not in args, "Sweep needs one VSM control and fixed time")
    return light.flag(args, "virtual-shadow-maps"), [a for a in args if a not in switches]


def stages(plan, asset, limit):
    require(count(limit) and limit <= 64, "Invalid live editor lamp capacity")
    _, receiver = next(series.patches(plan, asset, ""))
    positions = list(layouts(plan))
    for n in COUNTS:
        if n <= limit:
            for label, lamps in positions:
                yield f"{n:02}-{label}", dict(receiver, **dict(list(lamps.items())[:n]))


def compact(reply):
    rendering = reply["rendering"]
    vsm = rendering["virtual_shadow_maps"]
    data = {k: reply[k] for k in ("presented_frame", "revision", "presented_revision", "camera",
                                  "editor_panel", "viewport", "native_frame")}
    data["rendering"] = dict(lamp_series=rendering["lamp_series"],
                             gpu_passes=dict(restir_receivers=rendering["gpu_passes"]["restir_receivers"]),
                             virtual_shadow_maps={k: vsm[k] for k in (
                                 "allocated", "active", "fallback_reason", "layout", "capacity", "mapped",
                                 "requested", "static_reuse", "static_redraws", "posed_redraws", "c0_table",
                                 "clipmap_table", "last_overflow_pages") if k in vsm})
    return data


def inspect(root, plan, asset, base, initial, history, grid):
    info = base.request("features")
    editor_proof.presented(info, base.rev)
    limit = info["light.<id>"]["limit"]
    patches = list(stages(plan, asset, limit))
    require(info["change_limit"] >= limit + 1, "Insufficient editor patch capacity")
    require(not any(k.startswith("light.") for k in base.expected), "Need an isolated lamp sweep")
    # The ordinary series already restored the receiver. Its final revision
    # and fixed camera are the starting conditions of the sweep.
    stage = series.Staging(base.request, base.status, base.actor,
                           dict(revision=base.rev, values=base.expected), patches[-1][1] if patches else ())
    started = info["presented_frame"]
    last, previous = started, None
    results = []
    try:
        for name, patch in patches:
            first = stage.first(patch, last)
            edit = first["first_edit"]
            frames = []
            for index, label in enumerate(SAMPLES):
                if index == 1:
                    stage.wait_for_pose()
                reply = first if index == 0 else stage.request("frame", revision=stage.rev, native_frame=True)
                data = compact(reply)
                row, previous = series.read_frame(data, edit, stage.expected, initial, history,
                                                  previous, grid, set(), first=index == 0)
                require(row["presented_frame"] > last, "Replayed sweep capture")
                last = row["presented_frame"]
                png = base64.b64decode(reply["image"]["data"], validate=True)
                filename = f"sweep-{name}-{label}.png"
                data.update(actor=base.actor, change=edit["change"], file=filename, sha256=series.native_png(png))
                (root / filename).write_bytes(png)
                frames.append(data)
            results.append(dict(name=name, edit=edit, frames=frames))
    finally:
        restore = stage.cleanup()
    events = []
    if results:
        series.applied(restore, base.actor, stage.rev, dict.fromkeys(stage.owned), last)
        current = stage.status()
        editor_proof.presented(current, restore["revision"])
        require(current["presented_frame"] > restore["presented_frame"]
                and series.same_values(series.scope(current), base.expected), "Sweep placements were not restored")
        journal = base.request("events", after=results[0]["edit"]["change"] - 1)
        editor_proof.presented(journal, restore["revision"])
        events = editor_proof.check_events([s["edit"] for s in results] + [restore], journal)
        restore["verified_frame"] = current["presented_frame"]
        restore["values"] = series.scope(current)
    release.save_json(root / "lamp-sweep.json", dict(limit=limit, started=started, actor=base.actor,
                      revision=base.rev, stages=results, restore=restore, events=events))

def shadow(row, requested, prior, gaps):
    """Live reports have the current page table, not a clip interval."""
    vsm = row["rendering"]["virtual_shadow_maps"]
    active, alloc, reason = vsm["active"], vsm["allocated"], vsm["fallback_reason"]
    require(type(active) is bool and type(alloc) is bool, "Invalid VSM state")
    if not requested:
        require(not active and not alloc and reason == "disabled", "Unexpected VSM control")
    if not active:
        require(isinstance(reason, str) and reason and not vsm.get("mapped"), "Unexplained VSM fallback")
        if requested:
            gaps.add("VSM_" + reason)
        return False
    require(alloc and vsm["layout"] in sun_reuse.SPANS and vsm["capacity"] == 8
            and count(vsm["requested"]) and count(vsm["mapped"]) and 0 < vsm["mapped"] <= vsm["requested"],
            "Missing active VSM allocation")
    table = vsm["clipmap_table" if vsm["layout"] == "clipmap" else "c0_table"]
    require(table and table["eye"] == row["camera"]["eye_m"] and count(table["owner"]) and table["owner"]
            and count(table["serial"]) and table["serial"] > prior.get("serial", 0)
            and prior.get("owner", table["owner"]) == table["owner"], "Stale or unrelated VSM table")
    slots = table["cell_slots"]
    require(len(slots) == vsm["mapped"] == len({c for c, s in slots}) == len({s for c, s in slots})
            and all(count(c) and count(s) and s < vsm["capacity"] for c, s in slots), "Aliased VSM pages")
    sun_reuse.page_keys(table, vsm)
    prior.update(owner=table["owner"], serial=table["serial"])
    if reason or vsm.get("last_overflow_pages") or table.get("overflow_mask"):
        gaps.add("VSM_" + (reason or "overflow"))
    return True


def sources(lamps, row, reserved, records=None):
    """Match the same unique addresses in either sampled or eligible records."""
    lookup = {address(v): k for k, v in lamps.items()}
    matches = {}
    if records is None:
        records = row["light_samples"]["di_clip"]["sources"]
    for rank, source in records.items():
        w = source["words"]
        if w[13] != 2:
            continue
        sampled = (*coordinates(w[:3]), w[7])
        name = lookup.get(sampled)
        # A previous placement or an unrelated city light at the same
        # address would make the staged source attribution ambiguous.
        require(name or sampled not in reserved, "Sampled an inactive staged position")
        if name:
            require(tuple(w[8:11]) == point([0, -1, 0]), "Unexpected staged point direction")
            matches.setdefault(name, []).append(int(rank))
    unique = {r[0]: key for key, r in matches.items() if len(r) == 1}
    return unique, set(matches) - set(unique.values())


def sequence(frames):
    """Use one fixed DI cell and receiver surface across all three later observations."""
    fixed = {}
    for i, taps in enumerate(zip(*(f["sample"]["taps"] for f in frames[1:]))):
        if all(t["surface"] == taps[0]["surface"] and t["cell"] == taps[0]["cell"]
               and not t.get("moved") and set(t["ranks"]).intersection(f["ranks"])
               for t, f in zip(taps, frames[1:])):
            fixed[i] = taps
    return fixed


def statistics_for(cells):
    # The variance is temporal dispersion at fixed samples. Spatial contrast
    # and an absent measurement must never be reported as noise or zero error.
    result = dict(cells=len(cells))
    for label, key in (("raw", "current"), ("filtered", "output")):
        series_y = [[tap[key] for tap in seq] for seq in cells.values()]
        result[label] = None if not series_y else dict(
            mean_temporal_variance=statistics.mean(statistics.pvariance(y) for y in series_y),
            adjacent_delta=light.error_stats([b-a for y in series_y for a, b in zip(y, y[1:])]))
    return result


def read(root, requested):
    root = Path(root)
    baseline, inputs, run, samples = light.lamp_run(root)
    on, args = control(inputs["args"])
    require(on is requested and "sweep" in run["resolved_plan"], "Wrong sweep control")
    grid = lumen_receipts.clip_grid(root, inputs)
    saved = json.loads((root / "lamp-sweep.json").read_bytes())
    rev, last = saved["revision"], saved["started"]
    start = run["frames"][-1]
    require(saved["actor"] == run["actor"] and rev == start["revision"] and count(last)
            and last > start["presented_frame"], "Sweep did not follow the restored lamp series")
    initial = dict(camera=start["camera"], player=start["player"])
    values = start["values"]
    require(not any(k.startswith("light.") for k in values), "Occupied baseline")
    specs = list(stages(run["resolved_plan"], run["asset"], saved["limit"]))
    require(len(saved["stages"]) == len(specs), "Incomplete count or placement sweep")
    reserved = {address(v) for _, patch in specs for k, v in patch.items() if k.startswith("light.")}
    missing = [n for n in COUNTS if n > saved["limit"]]
    gaps = {"insufficient_editor_capacity"} if missing else set()
    report, records, vsm = {}, {}, {}
    previous = dict(samples[-1], lamp_clock=series.lamp_clock(start["light_samples"]))
    edits = []
    for (name, patch), saved_stage in zip(specs, saved["stages"]):
        edit, frames = saved_stage["edit"], saved_stage["frames"]
        require(saved_stage["name"] == name and len(frames) == len(SAMPLES), "Wrong sweep sample order")
        rev = series.applied(edit, run["actor"], rev, patch, last)
        edits.append(edit)
        values = series.updated(values, patch)
        lamps = {k: v for k, v in values.items() if k.startswith("light.")}
        highlighted = next(iter(lamps.values())) if len(lamps) == 1 else None
        same_pose = values[series.RECEIVER] == specs[0][1][series.RECEIVER]
        observations, states, found, ambiguous = [], [], set(), set()
        for index, (label, data) in enumerate(zip(SAMPLES, frames)):
            row, previous = series.read_frame(data, edit, values, initial, run["history"],
                                               previous, grid, gaps, first=index == 0)
            last_frame = row["presented_frame"]
            require(last_frame > last and data["actor"] == run["actor"] and count(data["change"])
                    and data["change"] == edit["change"], "Wrong lamp revision, actor or submission")
            last = last_frame
            filename = f"sweep-{name}-{label}.png"
            require(data["file"] == filename and series.native_png((root / filename).read_bytes()) == data["sha256"],
                    "Changed lamp sweep image")
            shadow_active = shadow(data, on, vsm, gaps)
            row["change"] = data["change"]
            actor = light.lamp_actor(row, values[series.RECEIVER], run["asset_details"])
            counters = light.lamp_stages(row, highlighted, values[series.RECEIVER], actor)
            if actor["state"] == "ordinary":
                lane = "people"
            else:
                lane = "hero_skin" if actor["hero_skin"] else None
            if counters["state"] != "recorded":
                gaps.add(name + "_receiver_" + counters["reason"])
            elif lane is None or not counters["receivers"][lane]["visits"]:
                gaps.add(name + "_receiver_unobserved")
            ranks, uncertain = sources(lamps, row, reserved)
            found.update(ranks.values())
            ambiguous.update(uncertain)
            di = row["light_samples"]["di_clip"]
            points = series.eligible_points(di, gaps)
            eligible = None
            if points is None:
                gaps.add(name + "_missing_eligible_table")
            else:
                eligible, multiple = sources(lamps, row, reserved, points)
                if multiple or set(eligible.values()) != set(lamps):
                    gaps.add(name + "_incomplete_eligible_lamps")
                for rank in eligible:
                    series.check_point_lobe(points[str(rank)]["words"])
                if index:
                    interval = series.settle_draws(values) + 1 if index == 1 else 1
                    require(last - states[-1]["frame"] == interval, "Wrong lamp sweep interval")
            if actor["state"] == "ordinary" and values[series.RECEIVER].get("live_pose"):
                gaps.add(name + "_ordinary_pose_fallback")
            observations.append(dict(sample=previous, ranks=ranks, eligible=eligible, actor=actor, route=row["restir_receivers"],
                                     active=shadow_active, stages=counters, lamp=highlighted,
                                     same_pose=same_pose, step=name))
            states.append(dict(sample=label, frame=last, serial=previous["serial"], dispatch=previous["dispatch"],
                               vsm_active=shadow_active, fallback=data["rendering"]["virtual_shadow_maps"]["fallback_reason"],
                               eligible=None if eligible is None else len(eligible),
                               sampled=len(ranks), attempted=di["attempted"], capacity=di["capacity"],
                               actor=actor["state"], agent_index=actor.get("agent_index"), receiver=lane,
                               response=counters.get("receivers", {}).get(lane)))
        stable = sequence(observations)
        if not stable:
            gaps.add(name + "_no_stable_staged_cell")
        if ambiguous:
            gaps.add(name + "_ambiguous_source")
        if set(lamps) - found:
            gaps.add(name + "_not_all_lamps_sampled")
        records[name] = observations
        covered = [set(obs["eligible"].values()) for obs in observations if obs["eligible"] is not None]
        common = set.intersection(*covered) if len(covered) == len(SAMPLES) else None
        report[name] = dict(revision=rev, placed=len(lamps), sampled=len(found), not_observed=len(set(lamps) - found),
                            eligible_every_draw=None if common is None else len(common),
                            ambiguous=sorted(ambiguous),
                            unsampled=sorted(set(lamps) - found - ambiguous), samples=states,
                            stability=statistics_for(stable))
    if edits:
        restore = saved["restore"]
        series.applied(restore, run["actor"], rev, dict.fromkeys(specs[-1][1]), last)
        require(count(restore["verified_frame"]) and restore["verified_frame"] > restore["presented_frame"]
                and series.same_values(restore["values"], start["values"]), "Missing verified restoration")
        edits.append(restore)
    else:
        require(saved["restore"] is None, "Unexpected cleanup for unavailable sweep")
    require(len(saved["events"]) == len(edits), "Incomplete sweep journal")
    editor_proof.check_events(edits, dict(gap=False, events=saved["events"]))
    settings = root / "settings.json"
    common = (dict(inputs, commits=baseline["commit"], args=args), run["asset"], run["asset_details"],
              run["resolved_plan"], start["values"], initial, saved["limit"],
              light.digest(settings.read_bytes()) if settings.exists() else None)
    result = dict(revision=baseline["commit"], actor=run["actor"], requested=on, limit=saved["limit"],
                  unsupported_counts=missing, stages=report, gaps=sorted(gaps))
    return common, records, result

def pair(name, enabled, disabled, gaps):
    """Give temporal deltas only for matched submissions and stable receiver samples."""
    left, right = sequence(enabled), sequence(disabled)
    common = set(left) & set(right)
    shared = {i for i in common if left[i][0]["surface"] == right[i][0]["surface"]}
    aligned, only_on, only_off = [], [], []
    for a, b in zip(enabled, disabled):
        route = ("history_validation", "source_list", "top_shadows", "tube_shadows",
                 "opaque", "people", "fog", "hair", "sources_suppressed", "sky_lights_enabled")
        require(all(a["route"].get(k) == b["route"].get(k) for k in route),
                "VSM comparison changed DI route")
        ra, rb = set(a["ranks"].values()), set(b["ranks"].values())
        only_on.append(sorted(ra - rb))
        only_off.append(sorted(rb - ra))
        if a.get("eligible") != b.get("eligible"):
            gaps.add(name + "_unmatched_eligible_ranks")
        da, db = a["sample"], b["sample"]
        clocks = [d.get("lamp_clock") for d in (da, db)]
        if any(clocks):
            require(all(clocks) and all(clocks[0][k] == clocks[1][k] for k in ("sim_time_s", "world_time_s")),
                    "Unmatched sweep clocks")
        same_actor = all(a["actor"].get(k) == b["actor"].get(k)
                         for k in ("state", "model", "reason", "pose_status", "hero_skin", "strands"))
        aligned.append(a["active"] and not b["active"] and same_actor and da["dispatch"] == db["dispatch"]
                       and da["parity"] == db["parity"])
    matched = [i for i in shared if all(aligned[1:]) and all(
        all(a[k] == b[k] for k in ("cell", "ranks", "lamps", "free"))
        for a, b in zip(left[i], right[i]))]
    if not matched:
        gaps.add(name + "_no_matched_sequence")
    if not all(aligned):
        gaps.add(name + "_unmatched_route_actor_or_draw")
    return dict(same_surface_cells=len(shared), matched_cells=len(matched), aligned_draws=aligned,
                only_sampled_on_by_draw=only_on, only_sampled_off_by_draw=only_off,
                on=statistics_for({i: left[i] for i in matched}),
                off=statistics_for({i: right[i] for i in matched}))


def occlusion(on, off):
    # Only the single lamp has an attributable GPU slot. Classify both
    # arms together so every later draw at each position must agree on
    # the receiver and pass the same room gates as the editor series.
    frames = []
    for records in (on, off):
        for name in ("01-origin", "01-translated"):
            draws = records.get(name, ())
            if len(draws) != len(SAMPLES):
                return None, None
            frames.extend(draws[1:])
    for lane, result in light.lamp_comparison(frames).items():
        positions = result["positions"]
        if (result["positive_and_blocked"] and len(positions) == 2
                and sum(len(p["steps"]) for p in positions) == len(frames)):
            blocked = next(p for p in positions if p["state"] == "blocked")
            return lane, blocked["steps"][0].split("-", 1)[1]
    return None, None


def verify(folder, against):
    signature, on, enabled = read(folder, True)
    baseline, off, disabled = read(against, False)
    require(signature == baseline and enabled["actor"] != disabled["actor"],
            "Expected independent matching runs differing only in VSM")
    gaps = set(enabled["gaps"] + disabled["gaps"])
    comparison = {k: pair(k, rows, off[k], gaps) for k, rows in on.items()}
    lane, blocked = occlusion(on, off)
    if not lane:
        gaps.add("no_single_lamp_positive_and_blocked_receiver")
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), on=enabled, off=disabled,
                matched=comparison, single_lamp_blocked_lane=lane, single_lamp_blocked_position=blocked,
                scope="First and three later native draws at fixed UVs. Raw and filtered DI luminance "
                      "variance and adjacent differences describe the three later observations. Other lights "
                      "may contribute. Eligibility in the ordered input precedes receiver tests. Sparse picks "
                      "report sampled positions separately. "
                      "Only the single-lamp counters identify a staged source. VSM covers the sun pages. "
                      "No per-lamp VSM assignment, door state, full-image noise or visual verdict.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("enabled", type=Path)
    parser.add_argument("--against", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.enabled, args.against), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

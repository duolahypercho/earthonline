"""Measure native card light during holds and a recorded sun step.

From native run python3 -m tools.earth_perf.radiosity_response ON --against OFF
Use --require static for the static subset. The default requires all three cases.
Exit 1 for missing measurements and 2 for invalid inputs. No task state changes.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

from . import light_receipts as light, lumen_receipts as lumen, radiosity_receipts as radio, sun_reuse
from .lumen_receipts import check, count, number, read

HOLD = 3


def inputs(folder, enabled):
    specs, vsm, (commit, args, settings) = light.clip_plan(folder)
    meta = read(folder / "inputs.json")
    check(meta.get("lumen_clip_evidence") is True and all(light.flag(args, k) is True for k in (
        "light-samples", "scene-light-capture", "devlogs", "lumen-radiosity")), "Missing clip radiosity request")
    flags = {}
    radio.layer(folder, meta, args, flags)
    check(flags.pop(radio.KEY, None) is enabled, "Expected explicit filter on and off layers")
    return specs, vsm, commit, args, settings, flags, lumen.clip_grid(folder, meta)


def series(folder, spec, vsm, commit, flags, grid, enabled, identity):
    doc = read(folder / (spec["name"] + ".json"))
    sun_reuse.clip_command(folder, doc, commit, identity)
    check(light.clip_sequence(spec, doc, commit, vsm) == 1, "Need every simulation tick for response")
    if "hour_step_at_s" in spec:
        check(doc.get("sun_clock") == "keyed", "Missing observed step clock")
    frames = []
    for tick, row in enumerate(doc["frames"]):
        view = light.clip_frame(folder, spec, doc, row, tick, tick)
        view.pop("sha256")
        view.update(size=[doc["width"], doc["height"]], day=doc["day_of_year"],
                    weather=doc["weather"], start=doc["world_time_s"])
        sample = row["light_samples"]
        lumen.check_grid(sample["uv"], grid)
        check(count(sample["frame"]) and (not frames or sample["frame"] == frames[-1]["scene"] + 1),
              "Stale scene-light sample")
        out = lumen.clip_cards(row)
        out.update(scene=sample["frame"], view=view)
        radio.verify_controls(out, flags)
        radio.attach(out, row, enabled)
        if out["state"] == "recorded":
            cache = row["lumen_evidence"]["surface_cache"]
            probes = out["card_probes"]
            check(count(probes["atlas"]) and probes["atlas"] == cache["lifecycle"]["atlas"]
                  and count(probes["frame"]), "Stale probe atlas")
            previous = frames[-1].get("card_probes") if frames else None
            if previous and previous["atlas"] == probes["atlas"]:
                check(probes["frame"] == previous["frame"] + 1, "Missing card draw")
            counts = out["tasks"]["P-L10"]["counters"]["temporal"]
            check(enabled or not counts["active"], "Filter retained samples on disabled draw")
            check(sum(t["history"] == "retained" for t in probes["samples"]) <= counts["retained"],
                  "Filter retained probes without GPU history")
        frames.append(out)
    return frames


def step_tick(spec, frames):
    """Require exactly one recorded clock edge at the declared instant. A ramp is not a step."""
    if "hour_step_at_s" not in spec:
        return None
    at, before, after = spec["hour_step_at_s"], spec["time_of_day"], spec["hour_end"] % 24
    check(number(at) and at > 0 and before % 24 != after, "Invalid light step")
    edge = next((i for i in range(len(frames)) if i / 60 >= at), None)
    check(edge is not None, "No observed step")
    for i, row in enumerate(frames):
        desired = before if i < edge else after
        check(abs(math.remainder(row["view"]["time_of_day"] - desired, 24)) <= 1e-9,
              "Recorded sun clock did not step at the planned tick")
    return edge


def pair(a, b):
    """Same surface, primitive, position, pose and light. Never key solely by a physical page."""
    check(a["frame"] == b["frame"] and a["view"] == b["view"], "Unmatched views")
    if a["state"] != "recorded" or b["state"] != "recorded":
        return {}, 0
    left, right = radio.observed(a), radio.observed(b)
    taps = {}
    dynamic = 0
    for key in left.keys() & right.keys():
        x, y = left[key], right[key]
        if x["direct"] != y["direct"]:
            continue
        if not key[0]:
            dynamic += 1
            continue
        owner = x["source"]["source"]["rt_key"]
        check(isinstance(owner, str) and owner and count(x["face"]) and x["face"] < 6
              and number(x["depth"]) and all(count(x[k]) for k in ("primitive", "geometry", "material", "normal", "flags"))
              and count(x["changes"]) and count(y["changes"]) and y["history"] == "uncached",
              "Invalid static probe or disabled history")
        # A new allocation cuts the sequence even if it happens to have the same bytes.
        identity = key + (a["card_probes"]["atlas"], b["card_probes"]["atlas"], x["page"], y["page"])
        taps[identity] = dict(owner=owner, page=x["page"], face=x["face"], direct=x["direct"],
                              on=radio.luma(x["indirect"]), off=radio.luma(y["indirect"]),
                              retained=x["history"] == "retained", unchanged=x["changes"] == y["changes"] == 0)
    return taps, dynamic


def first_half(values, baseline, delta):
    # Two consecutive samples exclude a lone spike, including at the last tick.
    above = [(v - baseline) / delta >= .5 for v in values]
    return next((i for i, (x, y) in enumerate(zip(above, above[1:])) if x and y), None)


def response(taps, edge):
    base, after = taps[:HOLD], taps[HOLD:]
    if base[-1]["direct"] == after[0]["direct"]:
        return None
    check(not after[0]["retained"], "Changed light retained history")
    if (any(t["direct"] != group[0]["direct"] for group in (base, after) for t in group)
            or not all(t["retained"] and t["unchanged"] for t in base + after[1:])):
        return None
    before = [t["off"] for t in base]
    tail = [t["off"] for t in after[-HOLD:]]
    if min(before) <= max(tail) and min(tail) <= max(before):
        return None  # No clean reference change above its own variation.
    delta = statistics.median(tail) - statistics.median(before)
    result = dict(tick=edge, owner=base[0]["owner"], page=base[0]["page"], face=base[0]["face"],
                  reference_delta=delta, observed_through_ticks=len(after)-1)
    for mode in ("on", "off"):
        baseline = statistics.median(t[mode] for t in base)
        result[mode + "_ticks"] = first_half([t[mode] for t in after], baseline, delta)
    on, off = result["on_ticks"], result["off_ticks"]
    result["extra_ticks"] = on - off if None not in (on, off) else None
    return result


def compare(spec, series, reference):
    check(len(series) == len(reference) > 0, "Unmatched clips")
    steady, changes, groups, frames, views = [], [], {}, [], []
    dynamic = unavailable = 0
    edge = step_tick(spec, series)

    def finish(key):
        run = groups.pop(key)
        if len(run) >= HOLD:
            start, first = run[0]
            steady.append(dict(start=start, end=run[-1][0], owner=first["owner"], page=first["page"],
                               face=first["face"], on_variance=statistics.pvariance(t["on"] for _, t in run),
                               off_variance=statistics.pvariance(t["off"] for _, t in run)))

    for tick, (a, b) in enumerate(zip(series, reference)):
        check(a["frame"] == tick, "Missing paired tick")
        taps, moving_candidates = pair(a, b)
        frames.append(taps)
        dynamic += moving_candidates
        unavailable += int(a["state"] != "recorded" or b["state"] != "recorded")
        view = a["view"]
        views.append((view["camera"], view["lens"]))
        fixed = tick and views[-1] == views[-2] and view["time_of_day"] == series[tick-1]["view"]["time_of_day"]
        for key in list(groups):
            t = taps.get(key)
            if (not fixed or not t or not t["retained"] or not t["unchanged"]
                    or t["direct"] != groups[key][-1][1]["direct"]):
                finish(key)
        for key, t in taps.items():
            # After a step, even a retained estimate can still be converging.
            # Reserve that whole interval for response measurements.
            if (edge is None or tick < edge) and t["retained"] and t["unchanged"]:
                groups.setdefault(key, []).append((tick, t))
    for key in list(groups):
        finish(key)
    if edge is not None and HOLD <= edge <= len(frames)-HOLD and all(v == views[0] for v in views):
        span = frames[edge-HOLD:]
        for key in sorted(set.intersection(*(set(group) for group in span))):
            event = response([group[key] for group in span], edge)
            if event:
                changes.append(event)
    steady.sort(key=lambda w: (w["start"], w["page"]))
    return dict(name=spec["name"], draws=len(frames), unavailable=unavailable, step_tick=edge,
                nonstatic_pairs=dynamic, stationary_windows=steady, light_steps=changes)


def verify(on, off):
    request = inputs(on, True)
    check(request == inputs(off, False), "Only the filter setting may differ")
    specs, vsm, commit, _, _, flags, grid = request
    identity, clips = {}, []
    for spec in specs:
        a, b = (series(folder, spec, vsm, commit, flags, grid, enabled, identity)
                for folder, enabled in ((on, True), (off, False)))
        clips.append(compare(spec, a, b))
    holds = sum(len(c["stationary_windows"]) for c in clips)
    steps = [e for c in clips for e in c["light_steps"]]
    measured = sum(e["extra_ticks"] is not None for e in steps)
    static = dict(state="measured" if holds and measured else "incomplete", steady_windows=holds,
                  measured_steps=measured, censored_steps=len(steps)-measured)
    return dict(commit=commit, executable=identity["exe_sha256"],
                state="partial" if holds or steps else "unavailable", static=static,
                moving=dict(state="unavailable", reason="No persistent actor and surface identity across poses"),
                disoccluded=dict(state="unavailable", reason="No preceding blocked probe and occluder identity"),
                clips=clips, scope="Outgoing card luminance before gathering. Variance covers retained holds of "
                "at least three ticks, excluding any step response. It can include scene variation. "
                "Lag is the first of two consecutive "
                "ticks reaching half the unfiltered median change from each run's baseline. Null means "
                "unobserved in the saved interval. A nonstatic pair or a missing page proves no motion or occlusion.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on", type=Path)
    parser.add_argument("--against", required=True, type=Path)
    parser.add_argument("--require", choices=("static", "all"), default="all")
    args = parser.parse_args(argv)
    try:
        report = verify(args.on, args.against)
        print(json.dumps(report, indent=2, allow_nan=False))
        classes = ("static",) if args.require == "static" else ("static", "moving", "disoccluded")
        return int(any(report[name]["state"] != "measured" for name in classes))
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError) as exc:
        print(f"Invalid paired radiosity clips: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

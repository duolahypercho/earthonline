"""Measure native card light during holds and a recorded sun step.

From native run python3 -m tools.earth_perf.radiosity_response ON --against OFF
Use --require static, moving or disoccluded for one class. The default requires all three.
Disoccluded requires a timed reveal, held noise and a separate step on the same card.
Exit 1 for missing measurements and 2 for invalid inputs. No task state changes.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import struct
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
            check(all(count(t["page"]) and t["page"] < cache["cards"] for t in probes.get("rejected", [])),
                  "Rejected probe outside its atlas")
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


def projection(t):
    """The native eight-word orthographic card transform, including owner slot."""
    words = t.get("projection")
    if words is None:
        return None
    check(isinstance(words, list) and len(words) == 8 and all(count(w) and w < 2**32 for w in words)
          and count(t["face"]) and t["face"] < 6 and words[3] == t["face"]
          and count(t["source"]["slot"]) and words[7] == t["source"]["slot"], "Wrong card projection")
    center = struct.unpack("<3f", struct.pack("<3I", *words[:3]))
    extent = struct.unpack("<3f", struct.pack("<3I", *words[4:7]))
    check(all(map(math.isfinite, center + extent)) and min(extent) > 0, "Invalid card bounds")
    return tuple(words)


def indexed(row):
    """A missing or duplicated projection supplies no evidence, even on a different page."""
    probes = row.get("card_probes", {})
    if row["state"] != "recorded" or "rejected" not in probes:
        return {}
    pages, items = set(), {}
    check(all("reason" not in t for t in probes["samples"])
          and all("reason" in t and "integrated" not in t for t in probes["rejected"]),
          "Ambiguous accepted and rejected card probes")
    for t in probes["samples"] + probes["rejected"]:
        check(count(t["page"]) and t["page"] not in pages, "Conflicting card page")
        pages.add(t["page"])
        transform = projection(t)
        if not transform or "rt_key" not in t["source"]["source"]:
            continue
        key = (json.dumps(t["source"], sort_keys=True), transform)
        items[key] = t if key not in items else None
    return {k: v for k, v in items.items() if v is not None}


def visibility(a, b, taps):
    """Only native rejected hits can establish obstruction in card space."""
    left, right = indexed(a), indexed(b)
    clear, blocked = {}, {}
    for key, t in taps.items():
        # The full paired identity includes the target primitive, depth and position.
        ray = t["ray"]
        if ray in left and ray in right:
            clear[ray] = (key, t)
    for ray in left.keys() & right.keys():
        x, y = left[ray], right[ray]
        if x.get("reason") != "other_owner" or y.get("reason") != "other_owner":
            continue
        fields = ("hit_slot", "hit_custom", "hit_depth")
        if any(x[k] != y[k] for k in fields):
            continue
        if not all(count(t["hit_slot"]) and t["hit_slot"] < 2**32 and t["hit_slot"] != ray[1][7]
                   and count(t["hit_custom"]) and t["hit_custom"] < 2**32
                   and number(t["hit_depth"]) and 0 <= t["hit_depth"] <= 1
                   and count(t["changes"]) for t in (x, y)):
            continue
        blocked[ray] = (x, y)
    return clear, blocked


def held_noise(sample, start):
    return dict(start=start, end=start+len(sample)-1,
                on_variance=statistics.pvariance(t["on"] for t in sample),
                off_variance=statistics.pvariance(t["off"] for t in sample),
                residual_variance=statistics.pvariance(t["on"]-t["off"] for t in sample))


def after_reveal(event, after, ray, key, tracks, series, reference, steps):
    """Do not reuse the initial clear level or either recovery crossing for steady noise."""
    event.update(held_noise=None, light_step=None)
    if event["extra_ticks"] is None:
        return
    start = event["clear_tick"]
    skip = max(HOLD, max(event["on_ticks"], event["off_ticks"]) + 2)
    if len(after) < skip + HOLD or not all(t["retained"] and t["unchanged"] for t in after[skip:]):
        return
    end = start + len(after)
    first = series[start]["view"]

    def continuous(n):
        view = series[n]["view"]
        return (view["camera"] == first["camera"] and view["lens"] == first["lens"]
                and all(run[n]["card_probes"]["frame"] == run[start]["card_probes"]["frame"] + n - start
                        for run in (series, reference)))

    if not all(continuous(n) for n in range(start, end)):
        return
    event["held_noise"] = held_noise(after[-HOLD:], end - HOLD)
    # The existing step verifier holds the same primitive, atlas, pages, position,
    # projection and view across the whole response. Also require an unambiguous
    # ray in every draw. No gap or unrelated step may complete this reveal.
    step = steps.get(key)
    if (step and step["tick"] == end
            and all(tracks[n][0].get(ray, (None,))[0] == key and continuous(n)
                    for n in range(end, len(tracks)))):
        event["light_step"] = step


def reveals(series, reference, frames, steps):
    """Clear, one or more observed closer blockers, then the same clear receiver."""
    tracks = [visibility(a, b, taps) for a, b, taps in zip(series, reference, frames)]
    events, exposed = [], set()
    for i, (clear, _) in enumerate(tracks):
        if i < 2:
            continue
        for ray in sorted(clear.keys() & tracks[i-1][1].keys()):
            key, now = clear[ray]
            j = i - 1
            while j > 0 and ray in tracks[j][1]:
                j -= 1
            old_key, old = tracks[j][0].get(ray, (None, None))
            if (old_key != key or old["direct"] != now["direct"] or now["retained"]
                    or not now["recaptured"] or not 0 <= now["depth"] <= 1):
                continue
            hour = series[i]["view"]["time_of_day"]
            if any(r["view"]["time_of_day"] != hour for r in series[j:i+1]):
                continue
            hits = [tracks[n][1][ray] for n in range(j+1, i)]
            if (not all(t["changes"] & 2 for t in hits[0])
                    or any(a["hit_depth"] >= now["depth"] for a, _ in hits)):
                continue
            # Each command must draw every intermediate tick in the same atlas.
            if any((x["page"], y["page"]) != now["pages"] for x, y in hits):
                continue
            if any(r[n]["card_probes"]["frame"] != r[j]["card_probes"]["frame"] + n - j
                   or r[n]["card_probes"]["atlas"] != r[j]["card_probes"]["atlas"]
                   for r in (series, reference) for n in range(j+1, i+1)):
                continue
            after = []
            for n in range(i, len(tracks)):
                target, t = tracks[n][0].get(ray, (None, None))
                if (target != key or t["direct"] != now["direct"] or series[n]["view"]["time_of_day"] != hour
                        or (n > i and not t["unchanged"])):
                    break
                after.append(t)
            # No radiance is inferred while hidden. Timing is relative to
            # the observed unfiltered clear level, from the first clear tick.
            level = statistics.median(t["off"] for t in after[:HOLD]) if len(after) >= HOLD else None
            event = dict(owner=now["owner"], page=now["page"], control_page=now["pages"][1],
                         face=now["face"], target_slot=ray[1][7], projection=ray[1],
                         primitive=now["primitive"], target_depth=now["depth"],
                         last_visible_tick=j, blocked_ticks=len(hits), clear_tick=i,
                         blockers=[dict(tick=j+1+n, slot=x["hit_slot"], custom=x["hit_custom"],
                                        depth=x["hit_depth"]) for n, (x, _) in enumerate(hits)],
                         farthest_blocker=max(x["hit_depth"] for x, _ in hits),
                         first_on=now["on"], first_off=now["off"], first_error=now["on"] - now["off"],
                         control_level=level, observed_through_ticks=len(after)-1)
            for mode in ("on", "off"):
                event[mode + "_ticks"] = (first_half([t[mode] for t in after], 0, level)
                                         if level is not None and level > 0 else None)
            on, off = event["on_ticks"], event["off_ticks"]
            event["extra_ticks"] = on - off if None not in (on, off) else None
            after_reveal(event, after, ray, key, tracks, series, reference, steps)
            events.append(event)
            if event["light_step"]:
                exposed.add(key)
    return events, exposed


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
        transform = projection(x)
        if transform != projection(y):
            continue
        pages = (x["page"], y["page"])
        identity = (key, a["card_probes"]["atlas"], b["card_probes"]["atlas"], pages, transform)
        taps[identity] = dict(owner=owner, page=x["page"], face=x["face"], direct=x["direct"],
                              ray=(json.dumps(x["source"], sort_keys=True), transform), pages=pages, depth=x["depth"],
                              primitive=x["primitive"], recaptured=bool(x["changes"] & y["changes"] & 2)
                              and x["history"] in ("uncached", "capture_changed"),
                              on=radio.luma(x["indirect"]), off=radio.luma(y["indirect"]),
                              retained=x["history"] == "retained", unchanged=x["changes"] == y["changes"] == 0)
    return taps, dynamic


def first_half(values, baseline, delta):
    # Two consecutive samples exclude a lone spike, including at the last tick.
    above = [(v - baseline) / delta >= .5 for v in values]
    return next((i for i, (x, y) in enumerate(zip(above, above[1:])) if x and y), None)


def response(taps, edge, *, moving=False):
    base, after = taps[:HOLD], taps[HOLD:]
    if base[-1]["direct"] == after[0]["direct"]:
        return None
    check(not after[0]["retained"], "Changed light retained history")
    if (any(t["direct"] != group[0]["direct"] for group in (base, after) for t in group)
            or (not moving and not all(t["retained"] and t["unchanged"] for t in base + after[1:]))):
        return None
    before = [t["off"] for t in base]
    tail = [t["off"] for t in after[-HOLD:]]
    if min(before) <= max(tail) and min(tail) <= max(before):
        return None  # No clean reference change above its own variation.
    delta = statistics.median(tail) - statistics.median(before)
    result = dict(tick=edge, owner=base[0]["owner"], page=base[0]["page"], face=base[0]["face"],
                  reference_delta=delta, observed_through_ticks=len(after)-1,
                  held_noise=held_noise(base, edge-HOLD))
    for mode in ("on", "off"):
        baseline = statistics.median(t[mode] for t in base)
        result[mode + "_ticks"] = first_half([t[mode] for t in after], baseline, delta)
    on, off = result["on_ticks"], result["off_ticks"]
    result["extra_ticks"] = on - off if None not in (on, off) else None
    return result


def vehicle_samples(frame):
    """Track only published rigid surfaces. Never extrapolate an ID from a slot."""
    result = {}
    if frame["state"] != "recorded":
        return result
    for tap in frame["card_probes"]["samples"]:
        src = tap["source"]
        actor, matrix = src.get("actor"), src.get("rigid_transform")
        if not actor or actor["kind"] != "vehicle" or matrix is None or not tap["integrated"]:
            continue
        shape = src["source"]
        check(count(actor["id"]) and actor["id"] < 1 << 64 and count(shape.get("rigid_kind"))
              and count(shape["model"]) and "rt_key" not in shape and tap["history"] == "uncached"
              and tap.get("projection") is None, "Invalid or retained moving owner")
        check(len(matrix) == 12 and all(number(x) for x in matrix), "Invalid rigid transform")
        # Equal bases on all compared draws permit translation only. This
        # avoids matching a second point on a rotating or deformed panel.
        axes = [matrix[i:i+3] for i in (0, 4, 8)]
        scale = math.hypot(*axes[0])
        check(scale > 0 and all(math.isclose(math.hypot(*axis), scale, rel_tol=1e-5) for axis in axes)
              and all(abs(sum(x*y for x, y in zip(a, b))) <= 1e-5*scale*scale
                      for i, a in enumerate(axes) for b in axes[:i]), "Nonrigid basis")
        surface = tuple(tap[k] for k in ("face", "geometry", "material", "primitive", "flags", "normal"))
        check(all(count(k) for k in surface) and surface[0] < 6, "Invalid vehicle surface")
        key = (actor["id"], shape["model"], shape["rigid_kind"], surface)
        # A duplicate cannot be disambiguated by TLAS address or physical page.
        result[key] = tap if key not in result else None
    return result


def moving_windows(series, reference, edge):
    """Three recorded draws per hold. Compare residuals on the same translating panel."""
    active, windows, events, crossed = {}, [], [], []
    prior_view = None
    for tick, (a, b) in enumerate(zip(series, reference)):
        view = a["view"]["camera"], a["view"]["lens"]
        if view != prior_view:
            active.clear()
        prior_view = view
        left, right = vehicle_samples(a), vehicle_samples(b)
        current = {}
        for key in sorted(left.keys() & right.keys()):
            x, y = left[key], right[key]
            if not x or not y or any(x[k] != y[k] for k in ("position_m", "direct", "depth")):
                continue
            transform = x["source"]["rigid_transform"]
            if transform != y["source"]["rigid_transform"]:
                continue
            center = transform[3::4]
            local = [u-v for u, v in zip(x["position_m"], center)]
            # Allow f32 subtraction error in city coordinates only.
            tolerance = max(1., *(abs(c) for c in center + x["position_m"])) * 2**-21
            basis = (tuple(v for i, v in enumerate(transform) if i % 4 != 3),
                     a["card_probes"]["atlas"], b["card_probes"]["atlas"])
            run = active.get(key, [])
            if run and (basis != run[0]["basis"] or math.dist(local, run[0]["local"]) > tolerance
                        or math.dist(center, run[-1]["center"]) <= tolerance
                        or (tick != edge and (x["direct"] != run[-1]["direct"]
                                              or a["view"]["time_of_day"] != run[-1]["hour"]))):
                run = []
            run.append(dict(tick=tick, center=center, local=local, basis=basis,
                            owner=key[0], page=x["page"], face=x["face"], direct=x["direct"],
                            hour=a["view"]["time_of_day"], retained=False,
                            on=radio.luma(x["indirect"]), off=radio.luma(y["indirect"])))
            current[key] = run
            if len(run) < HOLD:
                continue
            sample = run[-HOLD:]
            surface = dict(actor=key[0], model=key[1], geometry=x["geometry"], primitive=x["primitive"],
                           face=x["face"], local_offset_m=local)
            if (edge is None or tick < edge) and all(
                    v["direct"] == sample[0]["direct"] and v["hour"] == sample[0]["hour"] for v in sample):
                windows.append(dict(**surface, **held_noise(sample, sample[0]["tick"]),
                                    travel_m=math.dist(sample[0]["center"], center)))
            if edge is not None and tick == edge + HOLD - 1 and len(run) >= HOLD * 2:
                # Keep this list by reference. It grows only while the same
                # contiguous trajectory, camera and direct light persist.
                crossed.append((run, len(run) - HOLD*2, surface))
        active = current
    for run, start, surface in crossed:
        change = response(run[start:], edge, moving=True)
        if change:
            events.append({**change, **surface})
    return dict(steady_windows=windows, light_steps=events)


def compare(spec, series, reference):
    check(len(series) == len(reference) > 0, "Unmatched clips")
    steady, steps, groups, frames, views = [], {}, {}, [], []
    dynamic = unavailable = 0
    edge = step_tick(spec, series)

    def finish(key):
        run = groups.pop(key)
        if len(run) >= HOLD:
            start, first = run[0]
            steady.append(dict(owner=first["owner"], page=first["page"], face=first["face"],
                               **held_noise([t for _, t in run], start)))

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
                steps[key] = event
    events, exposed = reveals(series, reference, frames, steps)
    # A single post-reveal step cannot independently cover the static class.
    changes = [s for k, s in steps.items() if k not in exposed]
    steady.sort(key=lambda w: (w["start"], w["page"]))
    return dict(name=spec["name"], draws=len(frames), unavailable=unavailable, step_tick=edge,
                nonstatic_pairs=dynamic, stationary_windows=steady, light_steps=changes,
                moving=moving_windows(series, reference, edge),
                card_reveals=events)


def reveal_summary(events):
    timed = sum(e["extra_ticks"] is not None for e in events)
    windows = sum(e["held_noise"] is not None for e in events)
    steps = [e["light_step"] for e in events if e["light_step"]]
    measured = sum(e["extra_ticks"] is not None for e in steps)
    return dict(state="measured" if measured else "incomplete" if events else "unavailable",
                paired_reveals=len(events), timed=timed, steady_windows=windows,
                measured_steps=measured, censored_steps=len(steps)-measured,
                scope="A closer other-owner hit blocks the fixed card probe. Recovery is timed against "
                "its first clear control median. Noise uses three subsequent retained draws. "
                "Light lag requires a separate clock step on that same exposed card immediately "
                "after the hold. No screen-space visibility is inferred.")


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
    events = [e for c in clips for e in c["card_reveals"]]
    disoccluded = reveal_summary(events)
    windows = sum(len(c["moving"]["steady_windows"]) for c in clips)
    changed = [e for c in clips for e in c["moving"]["light_steps"]]
    delays = sum(e["extra_ticks"] is not None for e in changed)
    motion = dict(state="measured" if windows and delays else "incomplete" if windows or changed else "unavailable",
                  steady_windows=windows, measured_steps=delays, censored_steps=len(changed)-delays,
                  scope="Rigid vehicles in translation, fixed primitive and surface offset. Three consecutive "
                  "draws per hold. Moving cards are uncached on both arms. Residual is filter-enabled "
                  "minus reference. Scene variation may affect both.")
    complete = all(row["state"] == "measured" for row in (static, motion, disoccluded))
    return dict(commit=commit, executable=identity["exe_sha256"],
                state="measured" if complete else "partial" if holds or steps or events or windows or changed else "unavailable",
                static=static, moving=motion,
                disoccluded=disoccluded,
                clips=clips, scope="Outgoing card luminance before gathering. Variance covers matched holds of "
                "at least three ticks, excluding any step response. It can include scene variation. "
                "Lag is the first of two consecutive "
                "ticks reaching half the unfiltered median change from each run's baseline. Null means "
                "unobserved in the saved interval. A nonstatic pair or a missing page proves no motion or occlusion.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on", type=Path)
    parser.add_argument("--against", required=True, type=Path)
    parser.add_argument("--require", choices=("static", "moving", "disoccluded", "all"), default="all")
    args = parser.parse_args(argv)
    try:
        report = verify(args.on, args.against)
        print(json.dumps(report, indent=2, allow_nan=False))
        classes = ("static", "moving", "disoccluded") if args.require == "all" else (args.require,)
        return int(any(report[name]["state"] != "measured" for name in classes))
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError) as exc:
        print(f"Invalid paired radiosity clips: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

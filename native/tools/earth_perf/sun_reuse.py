"""Check native sun-page reuse from the release worker's clip folders.

From native/ run python3 -m tools.earth_perf.sun_reuse KEPT --cold COLD
--ordinary OFF [--two-level TWO] [--motion MOTION] [--motion-ordinary MOTION_OFF].
KEPT requests --sun-clipmap --keep-sun-pages. COLD disables cross-view
retention, but can still reuse static pages at a stationary camera.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from . import light_receipts as clip
from .light_receipts import count, finite, require


SWITCHES = ("virtual-shadow-maps", "sun-clipmap", "keep-sun-pages")
MODES = {"kept": (True, True, True), "cold": (True, True, False),
         "ordinary": (False, False, False), "two_level": (True, False, False)}
SPANS = {"clipmap": [1.5, 3, 6, 12, 24, 48], "two_level": [6, 12]}


def route(args, mode):
    # With the atlas explicitly disabled its subordinate options are inert.
    actual = tuple(clip.flag(args, k) for k in SWITCHES)
    return actual[0] is False if mode == "ordinary" else actual == MODES[mode]


def clip_plan(folder):
    """Include the frozen settings layer in the existing camera and build comparison."""
    specs, vsm, (commit, args, settings) = clip.clip_plan(folder)
    meta = json.loads((folder / "inputs.json").read_bytes())
    require(args.count("--settings-layer") == int("layer" in meta)
            and all(meta["args"].count("--" + k) + meta["args"].count("--no-" + k) <= 1 for k in SWITCHES)
            and not {"--out", "--shots", "--measured-defaults"}.intersection(args),
            "ambiguous clip capture arguments")
    if "layer" in meta:
        layer = meta["layer"]
        require(layer["path"] == "capture/settings-layer.json"
                and clip.digest((folder / layer["path"]).read_bytes()) == layer["sha256"],
                "settings layer digest mismatch")
        args[args.index("--settings-layer") + 1] = layer["sha256"]
    return specs, vsm, (commit, args, settings)


def clip_command(folder, doc, commit, identity):
    """Bind every clip to its exact worker request and one release and default prefix."""
    meta = json.loads((folder / "inputs.json").read_bytes())
    args = meta["args"]
    captures = {"--clip": meta["camera"]["path"]}
    if "layer" in meta:
        captures["--settings-layer"] = meta["layer"]["path"]
    # fixed_command verifies the native executable, frozen paths under --out
    # and the entire request suffix. Never reconstruct defaults from today's tree.
    run = dict(identity, commit=commit, args=args, captures=captures)
    try:
        line = clip.fixed_command(run, doc)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"wrong rendered switch or release: {exc}") from exc
    defaults = run["defaults"]
    marker = "--measured-defaults"
    require(line[0] and not line[0].startswith("--") and line[-1] and line.count("--clip") == 1,
            "invalid native clip launch")
    if "--no-measured-defaults" in args:
        require(not defaults, "unexpected defaults on explicit opt-out")
    else:
        # measured::add_missing never inserts an explicitly supplied control.
        explicit = {s.replace("--no-", "--", 1) for s in args if s.startswith("--")}
        require(defaults[-1:] == [marker] and defaults.count(marker) == 1
                and all(s.startswith("--") and not s.startswith("--no-") for s in defaults[:-1])
                and not explicit.intersection(defaults), "invalid measured defaults")
    identity.update(exe_sha256=run["exe_sha256"], defaults=defaults)
    return line


def inputs(folder, mode):
    specs, _, (revision, args, settings) = clip_plan(folder)
    meta = json.loads((folder / "inputs.json").read_bytes())
    require(route(meta["args"], mode),
            f"wrong {mode} shadow switches")
    plan = args.pop(args.index("--clip") + 1)
    controls = {prefix + key for key in SWITCHES for prefix in ("--", "--no-")}
    common = [a for a in args if a not in controls]
    return specs, plan, (revision, common, settings)


def page_keys(table, vsm):
    """Match world cells across window shifts, never just physical slot numbers."""
    spans = SPANS[vsm["layout"]]
    origin = table["origin"]
    require(table["span_m"] == spans and len(origin) == len(spans)
            and all(len(a) == 2 and all(type(i) is int for i in a) for a in origin)
            and len(table["axes"]) == 2 and all(map(clip.xyz, table["axes"]))
            and len(table["view_proj_columns"]) == 4
            and all(len(c) == 4 and all(map(finite, c)) for c in table["view_proj_columns"])
            and count(table["source_epoch"]), "invalid page projection")
    pages = {}
    for cell, slot in table["cell_slots"]:
        level, local = divmod(cell, 64)
        require(level < len(spans), "page outside clipmap levels")
        x, y = origin[level]
        pages[slot] = (level, x + local % 8, y + local // 8)
    mapped = sum(1 << slot for slot in pages)
    redraw = table["static_redraw_mask"]
    require(count(redraw) and not redraw & ~mapped and bin(redraw).count("1") == vsm["static_redraws"]
            and len(pages) == vsm["posed_redraws"] == vsm["static_redraws"] + vsm["static_reuse"],
            "static reuse disagrees with the submitted slot mask")
    return pages


def feedback(vsm, table, last):
    """The async receipt belongs to an earlier submission, even on a fixed pose."""
    receipt = vsm.get("overflow_receipt")
    caster = vsm.get("caster_feedback")
    if receipt is None and caster is None:
        require(not vsm["last_overflow_pages"] and vsm.get("feedback_age") is None,
                "missing page feedback")
        return None
    require(isinstance(receipt, dict) and isinstance(caster, dict), "incomplete caster receipt")
    age = vsm["feedback_age"]
    serial = receipt["serial"]
    # State::hints accepts at most bounds::FEEDBACK_SLOTS submitted frames.
    require(count(age) and 1 <= age <= 6 and count(serial) and serial > 0 and serial >= last
            and (not table or (table["serial"] - serial == age and receipt["owner"] == table["owner"]))
            and receipt["owner"] == caster["owner"]
            and serial == caster["serial"] and receipt["mask"] == caster["cascade_fallback"],
            "stale or mismatched caster feedback")
    draws = caster["redraw_commands"]
    require(vsm["caster_capacity_per_page"] == 512 and len(draws) == vsm["capacity"] and all(map(count, draws))
            and sum(1 << i for i, n in enumerate(draws)
                    if n > vsm["caster_capacity_per_page"]) == receipt["mask"],
            "overflow mask disagrees with completed draws")
    return serial


def inspect(folder, spec, commit, mode, identity, *, walking=False, caster_check=None):
    raw = json.loads((folder / (spec["name"] + ".json")).read_bytes())
    enabled, pyramid, _ = MODES[mode]
    step = clip.clip_sequence(spec, raw, commit, enabled, walking=walking)
    command = clip_command(folder, raw, commit, identity)
    require(route(command, mode)
            and raw["sun_clock"] in ("fixed", "keyed", "simulation")
            and raw["day_of_year"] == spec.get("day_of_year", raw["day_of_year"]),
            "wrong rendered switch, clock or calendar")
    layout = "clipmap" if pyramid else "two_level"
    previous, old_keys, frames = {}, {}, []
    gaps, fallback, counts, depth, events = set(), Counter(), Counter(), Counter(), Counter()
    last_serial = 0
    waiting_cut = False
    owner = last_tick = last_table = None
    for n, row in enumerate(raw["frames"]):
        tick = n * step
        frame = clip.clip_frame(folder, spec, raw, row, n, tick, walking=walking)
        if walking:
            frame["player"] = {k: row["player"][k] for k in ("step", "feet")}
        vsm = row["virtual_shadow_maps"]
        result = clip.clip_pages(vsm, enabled, previous, max(0, tick-step+1), frame, gaps)
        if result["fallback"]:
            fallback[result["fallback"]] += 1
        if vsm["allocated"]:
            delta = vsm["interval"]
            counts.update({k: delta[k] for k in clip.PAGE_COUNTS})
            depth.update({k: delta["depth_samples"][k] for k in clip.SAMPLE_COUNTS})
            require(delta["held_after"] == delta["held_before"] + delta["allocations"]
                    - delta["invalidated"] - delta["evicted"], "page residency does not balance")
            if n and step == 1 and math.dist(frame["camera"][:3], frames[-1]["camera"][:3]) > 6:
                events["camera_cuts"] += 1
                require(not delta["static_reuse"] and delta["invalidated"] >= delta["held_before"]
                        and not vsm.get("caster_feedback"), "stale page or feedback survived camera cut")
                waiting_cut = delta["held_before"] > 0
        key = "clipmap_table" if pyramid else "c0_table"
        if vsm["allocated"] and (vsm["active"] or vsm.get("overflow_receipt") or vsm.get("caster_feedback")):
            seen = feedback(vsm, vsm.get(key), last_serial)
            if seen is None:
                gaps.add("no_completed_feedback")
            elif seen == last_serial:
                require(not delta["receipts"] and vsm["caster_feedback"] == previous.get("caster_feedback"),
                        "replayed or mutated caster feedback")
            else:
                last_serial = seen
                events["distinct_caster_receipts"] += 1
        if vsm["active"]:
            require(vsm["layout"] == layout and vsm["capacity"] == 8,
                    "unexpected active sun-page layout")
            table, old = vsm[key], previous.get(key)
            require(count(table["owner"]) and table["owner"] > 0
                    and (owner is None or (owner == table["owner"]
                         and table["serial"] - last_table >= tick - last_tick)), "stale page table after gap")
            owner, last_tick, last_table = table["owner"], tick, table["serial"]
            keys = page_keys(table, vsm)
            require(vsm["static_redraws"] <= delta["static_redraws"]
                    and vsm["static_reuse"] <= delta["static_reuse"], "draw exceeds its VSM interval")
            if waiting_cut:
                events["recovered_cuts"] += 1
                waiting_cut = False
            events["active_frames"] += 1
            events["full_residency_frames"] += int(len(keys) == vsm["capacity"])
            if old:
                sun_moved = frame["time_of_day"] != frames[-1]["time_of_day"]
                camera_moved = frame["camera"] != frames[-1]["camera"]
                same_axes = table["axes"] == old["axes"]
                if not sun_moved:
                    require(same_axes, "light basis changed at a fixed sun clock")
                if camera_moved and table["origin"] != old["origin"] and same_axes:
                    events["window_crossings"] += 1
                if sun_moved and not same_axes and not camera_moved:
                    events["sun_changes"] += 1
                    events["invalidated_during_sun_changes"] += delta["invalidated"]
                    if step == 1:
                        require(not vsm["static_reuse"], "page reused after sun basis change")
                # A page keeps its light-space XY and its C0 depth row. The
                # camera's other projection rows can move independently.
                if (not sun_moved and same_axes and table["source_epoch"] == old["source_epoch"]
                        and all(a[2:] == b[2:] for a, b in
                                zip(table["view_proj_columns"], old["view_proj_columns"]))):
                    reused = sum(old_keys.get(s) == cell and not table["static_redraw_mask"] & (1 << s)
                                 for s, cell in keys.items())
                    events["moving_view_reused_slots" if camera_moved else "fixed_view_reused_slots"] += reused
                    if camera_moved:
                        # Unsaved intermediate draws may have replaced a slot
                        # and restored it. Count only the provable lower bound.
                        events["retained_while_moving"] += max(0, reused - delta["allocations"])
            old_keys = keys
        else:
            require(not vsm.get("clipmap_table") and not vsm.get("c0_table")
                    and (vsm["allocated"] or not (vsm.get("caster_feedback") or vsm.get("overflow_receipt"))),
                    "stale inactive page data")
        if caster_check is not None:
            frame["casters"] = caster_check(row)
        frames.append(frame)
        previous = vsm
    context = {k: raw.get(k) for k in ("width", "height", "look_debug", "weather", "day_of_year", "sky_state_input",
                                        "world_time_s", "rail_time_s", "time_of_day", "sun_clock")}
    return dict(context=context, frames=frames, fallback_frames=fallback, signals=sorted(gaps),
                pages=counts, depth_samples=depth, events=events)


def compare(base, run, other, control):
    """A display difference locates frames for review. It cannot isolate a shadow."""
    require(run["context"] == control["context"], "unmatched clip environment")
    size = tuple(run["context"][k] for k in ("width", "height"))
    result = dict(frames=0, changed_pngs=0, worst=None)
    total = 0
    try:
        from PIL import Image, ImageChops, ImageStat
    except ImportError:
        Image = None
    require(len(run["frames"]) == len(control["frames"]), "different clip lengths")
    for a, b in zip(run["frames"], control["frames"]):
        require(all(a[k] == b[k] for k in ("file", "sim_frame", "time_of_day", "camera", "lens")),
                f"unmatched camera or clock at {a['file']}")
        require(a.get("player") == b.get("player"), f"unmatched player at {a['file']}")
        result["frames"] += 1
        result["changed_pngs"] += int(a["sha256"] != b["sha256"])
        if Image is None:
            continue
        with Image.open(base / a["file"]) as x, Image.open(other / b["file"]) as y:
            require(x.size == y.size == size, "wrong native image size")
            diff = ImageChops.difference(x.convert("RGB"), y.convert("RGB"))
            error = sum(ImageStat.Stat(diff).mean) / 3
            total += error
            if not result["worst"] or error > result["worst"]["mean_abs_rgb8"]:
                result["worst"] = dict(file=a["file"], mean_abs_rgb8=error,
                                       peak_rgb8=max(channel[1] for channel in diff.getextrema()))
    result["mean_abs_rgb8"] = total / result["frames"] if Image else None
    return result


def verify(kept, cold, ordinary, *, two_level=None, motion=None, motion_ordinary=None):
    require(motion or not motion_ordinary, "motion control requires a motion report")
    clips, gaps = {}, set()
    totals, depth = Counter(), Counter()
    expected = None
    identity = {}
    groups = [dict(kept=kept, cold=cold, ordinary=ordinary, two_level=two_level)]
    if motion:
        groups.append(dict(kept=motion, ordinary=motion_ordinary))
    for sources in groups:
        folders = {mode: Path(path) for mode, path in sources.items() if path}
        specs, plan, profile = inputs(folders["kept"], "kept")
        if expected is None:
            expected = profile
        require(expected == profile, "unmatched supplemental release or settings")
        for mode, folder in folders.items():
            if mode != "kept":
                require(inputs(folder, mode)[1:] == (plan, expected),
                        f"unmatched {mode} release or inputs")
        for spec in specs:
            name = spec["name"]
            require(name not in clips, "duplicate clip name across reports")
            runs = {}
            for mode, folder in folders.items():
                try:
                    runs[mode] = inspect(folder, spec, expected[0], mode, identity)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    raise ValueError(f"{mode}/{name}: {exc}") from exc
            kept_run = runs["kept"]
            totals.update(kept_run["events"])
            depth.update(kept_run["depth_samples"])
            comparisons = {}
            for mode, run in runs.items():
                if mode != "kept":
                    comparisons[mode] = compare(folders["kept"], kept_run, folders[mode], run)
                    if comparisons[mode]["mean_abs_rgb8"] is None:
                        gaps.add("pixel_comparison_needs_pillow")
                if mode == "ordinary" and run["signals"]:
                    gaps.add(f"{name}:ordinary_control_unconfirmed")
                if mode != "ordinary":
                    if "unavailable" in run["signals"]:
                        gaps.add(f"{name}:{mode}:unavailable")
                    if "no_completed_feedback" in run["signals"]:
                        gaps.add(f"{name}:{mode}:missing_feedback")
                    if run["depth_samples"]["clipmap_repeated_reads"]:
                        gaps.add(f"{name}:{mode}:repeated_lookups")
                    if kept_run["events"]["active_frames"] and not run["depth_samples"]["mapped"]:
                        gaps.add(f"{name}:{mode}:no_mapped_receivers")
                    if mode == "cold" and run["events"]["retained_while_moving"]:
                        gaps.add(f"{name}:cold_control_retained_pages")
            for run in runs.values():
                frames = run.pop("frames")
                run["rendered_hours"] = [frames[0]["time_of_day"], frames[-1]["time_of_day"]]
            clips[name] = dict(runs=runs, comparisons=comparisons)
    for event in ("fixed_view_reused_slots", "retained_while_moving", "full_residency_frames",
                  "window_crossings", "sun_changes", "invalidated_during_sun_changes", "recovered_cuts"):
        if not totals[event]:
            gaps.add("no_" + event)
    if not depth["mapped"] or not depth["clipmap_address_reads"]:
        gaps.add("no_clipmapped_depth_returned")
    if motion and not motion_ordinary:
        gaps.add("missing_motion_reference")
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), commit=expected[0], clips=clips,
                exe_sha256=identity["exe_sha256"],
                scope="Intervals exclude warmup. Receipts can lag the submitted page table. Reused slots "
                      "match the preceding saved world cell and depth transform. Retention excludes possible "
                      "reallocations between samples. RGB differences include "
                      "all scene changes. Review images separately for visible shadow defects.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kept")
    parser.add_argument("--cold", required=True)
    parser.add_argument("--ordinary", required=True)
    parser.add_argument("--two-level")
    parser.add_argument("--motion")
    parser.add_argument("--motion-ordinary")
    try:
        report = verify(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0 if report["state"] == "observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

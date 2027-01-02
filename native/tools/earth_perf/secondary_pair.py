"""Validate bounded sun and probe source ranges from two native motion reports.

From native run python3 -B -m tools.earth_perf.secondary_pair BANK_VIEWS BANK_CONTROL.
Exit 0 for observed paired ranges, 1 for incomplete evidence and 2 for invalid data.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys

from . import light_receipts as clips
from .light_receipts import count, finite, flag, require
from .sun_reuse import clip_command, clip_plan

if __package__.startswith("tools."):
    from ..critic import cluster_feedback, model_hits, nanite_play
else:
    from critic import cluster_feedback, model_hits, nanite_play

CITY = ("--no-nanite-city", "--nanite-city")
BINS = dict(banked=16, static_trimmed=16, static_kept=16, ordinary_models=64)
GEOMETRY = ("object", "kind", "group", "role", "material", "base_vertex",
            "source_first", "source_count", "min", "max")


# Addresses belong to one local upload. Verify them against its source draw
# before comparing the same placed primitive across two independent allocators.
PRIMITIVE = ("object", "source", "revision", "part", "resolved_material",
             "upload_sha256", "index_count")


def verify_upload(item, serial, frame, asset, target, tracked):
    u = item.get("upload")
    if u is None:
        return
    require(isinstance(u, dict)
            and all(count(u[k]) and u[k] < 2**32 for k in
                    ("base_object", "base_index", "index_offset", "group", "scene_id", "part",
                     "resolved_material", "first_index", "index_count"))
            and type(u["base_vertex"]) is int and u["base_vertex"] == item["base_vertex"]
            and u["base_object"] + u["part"] == u["scene_id"] == item["object"]
            and u["base_index"] + u["index_offset"] == u["first_index"] == item["source_first"]
            and u["index_offset"] % 3 == 0 and u["index_count"] == item["source_count"]
            and u["group"] == item["group"] and u["resolved_material"] == item["material"]
            and count(u["frame"]) and u["frame"] == frame
            and count(u["serial"]) and u["serial"] == serial, "upload differs from submitted draw")
    require(isinstance(u["source"], str) and u["source"].strip()
            and isinstance(u["object"], str) and re.fullmatch("[0-9a-f]{16}", u["object"])
            and all(isinstance(u[k], str) and re.fullmatch("[0-9a-f]{64}", u[k])
                    for k in ("revision", "upload_sha256")), "invalid upload identity")
    if asset:
        require(all(u[k] == asset[k] for k in PRIMITIVE), "upload differs from camera registration")
    if target:
        require(tracked.get(u["object"]) == target and all(u[k] == target[k] for k in ("revision", "source")),
                "upload differs from tracked model")


def same_source(item, full):
    addresses = ("base_vertex", "source_first")
    require(all(item[k] == full[k] for k in GEOMETRY if k not in addresses),
            "different source geometry or material")
    moved = any(item[k] != full[k] for k in addresses)
    left, right = item.get("upload"), full.get("upload")
    if "upload" in item or "upload" in full or moved:
        require(left is not None and right is not None,
                "paired upload identity required for new or relocated spans")
        require(all(left[k] == right[k] for k in (*PRIMITIVE, "index_offset")),
                "different uploaded primitive or material")
    return moved


def inputs(folder, enabled):
    nanite_play.check_log(folder / "result.log", editor=False)
    specs, vsm, (commit, args, settings) = clip_plan(folder)
    require([a for a in args if a in CITY] == [CITY[enabled]]
            and all(flag(args, k) for k in ("virtual-geometry", "shared-geometry", "nanite-pages",
                                           "nanite-lod", "cluster-view", "bounded-draws"))
            and "--no-bounded-draws" not in args and "--no-count-emulation" not in args
            and all(flag(args, k) is False for k in ("indirect-count", "model-lods", "probe-grid"))
            and flag(args, "probe") is not False, "wrong bounded secondary controls")
    args[args.index(CITY[enabled])] = "<city>"
    return specs, vsm, commit, args, settings


def span(row, commands, enabled, *, ordinary_kind=4):
    require(all(count(row[k]) and row[k] < 2**32 for k in
                ("slot", "object", "kind", "group", "role", "material", "source_first",
                 "source_count", "first", "count", "leaves"))
            and type(row["base_vertex"]) is int and -(2**31) <= row["base_vertex"] < 2**31
            and row["slot"] < commands and clips.xyz(row["min"]) and clips.xyz(row["max"])
            and all(x <= y for x, y in zip(row["min"], row["max"])), "invalid source span")
    total, kept = row["source_count"], row["count"]
    offset = row["first"] - row["source_first"]
    require(kept > 0 and offset >= 0 and offset + kept <= total and row["source_first"] + total < 2**32
            and total % 3 == kept % 3 == offset % 3 == 0, "range outside source triangles")
    if row["bank"] is not None:
        require(enabled and count(row["bank"]) and row["bank"] < 16
                and row["leaves"] > 1 and row["kind"] == 4, "unexpected banked model")
        return "banked"
    if not row["leaves"]:
        require(row["kind"] == ordinary_kind and total == kept, "ordinary source mismatch or trimmed range")
        return "ordinary_models"
    require(row["leaves"] > 1, "invalid shared leaf count")
    return "static_trimmed" if kept < total else "static_kept"


def ranges(source, enabled, serial, view, trimmed):
    commands, planes = source["commands"], source["planes"]
    require(source["valid"] is True and count(source["serial"]) and source["serial"] == serial > 0
            and count(source["view"]) and source["view"] == view and count(commands)
            and count(source["bound"]) and commands <= source["bound"] < 2**32, "wrong serial, view or list bound")
    require((not commands and planes is None) or (commands and isinstance(planes, list)
            and len(planes) == 6 and all(isinstance(p, list) and len(p) == 4
            and all(map(finite, p)) and any(p[:3]) for p in planes)), "missing view planes")
    bins, slots, objects, banks = Counter(), set(), set(), set()
    changes = 0
    for item in source["spans"]:
        bins[span(item, commands, enabled)] += 1
        require(item["slot"] not in slots and item["object"] not in objects, "duplicate submitted span")
        slots.add(item["slot"])
        objects.add(item["object"])
        if item["bank"] is not None:
            require(item["bank"] not in banks, "duplicate secondary bank")
            banks.add(item["bank"])
        changes += item["count"] < item["source_count"]
    lost = source["omitted"]
    require(set(lost) == set(BINS) and not lost["banked"]
            and all(count(lost[k]) and bins[k] <= cap and (not lost[k] or bins[k] == cap)
                    for k, cap in BINS.items()) and len(slots) + sum(lost.values()) <= commands
            and changes + lost["static_trimmed"] == trimmed, "inconsistent trim or omission totals")


def owner_at(item, planes, camera, history, tracked):
    """Use the source tick's assignment, never the bank occupied on readback."""
    bank = item["bank"]
    owner = camera.get(bank)
    require(owner and owner["object"] == item["object"] and owner["source"] == "Model"
            and owner["secondary_view_leaves"] == item["leaves"], "wrong source bank or leaf count")
    leaves = [r for r in history[bank][1] if not r[14]]
    require(len(leaves) == item["leaves"] and sum(max(r[9], r[11]) for r in leaves)
            == item["source_count"], "geometry differs from the published leaves")
    # Each leaf holds a disjoint set of source triangles. Positive support on
    # every plane means it cannot have failed the conservative rejection test.
    def visible(r):
        return all(sum(v * r[k + (4 if v >= 0 else 0)] for k, v in enumerate(p[:3])) + p[3] >= 0
                   for p in planes)
    require(sum(max(r[9], r[11]) for r in leaves if visible(r)) <= item["count"],
            "submitted range shorter than the visible leaf geometry")
    asset = owner["binding"]
    if asset:
        require((asset["first_index"], asset["index_count"], asset["resolved_material"]) ==
                (item["source_first"], item["source_count"], item["material"]),
                "source range or material differs from camera registration")
        target = tracked.get(asset["object"])
        if target:
            require((target["group"], target["source"], target["revision"]) ==
                    (item["group"], asset["source"], asset["revision"]), "wrong tracked placement")
    return asset


def frame_state(c, history, row, tracker, enabled):
    tracked = tracker.read(row, "enabled" if enabled else "ordinary") if tracker.names else {}
    roster, pages = c.get("roster"), c.get("nanite_pages")
    if not roster or not pages or not pages.get("coverage"):
        history.clear()
        return None
    cover = pages["coverage"]
    serial = c["submitted_serial"]
    require(cover["frame"]["submitted_serial"] == serial and cover["parked"] is False and cover["frame"]["diagnostics"] is True
            and all(roster[k] is cover[k] for k in ("camera", "model_pages_enabled", "secondary_view_banks"))
            and all(type(roster[k]) is bool for k in ("camera", "model_pages_enabled", "secondary_view_banks")),
            "wrong secondary camera coverage")
    if not enabled:
        require(not roster["camera"] and not roster["model_pages_enabled"] and not roster["secondary_view_banks"]
                and not any(a["source"] == "Model" for a in (*roster["active"], *cover["active"])),
                "ordinary control retained model banks")
        return {}, {}, tracked, set()
    if not roster["secondary_view_banks"]:
        history.clear()
        return {}, {}, tracked, set()
    require(roster["camera"] and roster["model_pages_enabled"] and c["shared_geometry"] is True
            and pages["applied"] is True and pages["nanite_lod"] is True, "inactive shared camera")
    require(len(roster["active"]) == len(cover["active"]) <= 16,
            "inconsistent current camera submission")
    owners = {}
    for a, b in zip(roster["active"], cover["active"]):
        require(all(a[k] == b[k] for k in ("bank", "object", "first_serial", "source", "secondary_view_leaves"))
                and a["tile"] == b["owner"] and count(a["bank"]) and a["bank"] < 16
                and a["bank"] not in owners and count(a["first_serial"]) and 0 < a["first_serial"] <= serial,
                "wrong secondary leaf attribution")
        owners[a["bank"]] = dict(a, binding=model_hits.source(a, b) if a["source"] == "Model" else None)
    if cluster_feedback.clip_banks(c, history, roster["active"]) is None:
        return None
    # Delayed camera samples cannot identify the owner of the current draw.
    samples = set()
    if c["consumed_serial"] == cover["frame"]["consumed_serial"] == serial:
        cluster_feedback.selections(c, None, None, set())
        # A split refines a group without drawing that group.
        samples = {s["object"] for s in c.get("visible_samples", ()) if s["level"] != "split"}
    return owners, history.copy(), tracked, samples


def observe(kind, record, source, serial, enabled, camera, counters):
    if kind == "sun":
        mask, trimmed = record["cascade_mask"], record["trimmed"]
        require(count(mask) and 0 < mask <= 7 and len(trimmed) == 3 and all(map(count, trimmed))
                and all(not n or mask & (1 << i) for i, n in enumerate(trimmed)), "bad cascade mask")
        views = [(i, trimmed[i]) for i in range(3) if mask & (1 << i)]
    else:
        face = record["face"]
        require(count(face) and face < 6 and count(record["trimmed"]), "bad probe face")
        views = [(face, record["trimmed"])]
    require(record["within_bounds"] is True and count(record["rejected"]), "unbounded secondary list")
    if source is None:
        counters[kind + "_missing_sources"] += 1
        return {}
    lists = source if kind == "sun" else [source]
    require(len(lists) == len(views), "missing active list")
    result = {}
    for (view, trims), s in zip(views, lists):
        ranges(s, enabled, serial, view, trims)
        counters[kind + "_lists"] += 1
        counters[kind + "_omitted"] += sum(s["omitted"].values())
        spans = {}
        for item in s["spans"]:
            banked = item["bank"] is not None
            if not banked and item["leaves"]:
                counters[kind + "_static"] += 1
                continue
            if enabled != banked:
                continue
            if not camera:
                counters[kind + "_no_camera_record"] += 1
                continue
            owners, history, tracked, samples = camera
            target = next((m for m in tracked.values() if m["group"] == item["group"]), None)
            asset = owner_at(item, s["planes"], owners, history, tracked) if banked else None
            verify_upload(item, serial, record["frame"], asset, target, tracked)
            if target and asset:
                require(tracked.get(asset["object"]) == target, "wrong tracked object key")
            spans[item["object"]] = dict(item, tracked=target and target["id"],
                camera_sample=item["object"] in samples, part=asset and asset["part"])
        result[view] = dict(serial=serial, planes=s["planes"], spans=spans,
                            frame=record["frame"], bound=s["bound"], commands=s["commands"])
    return result


def run(folder, spec, enabled, commit, vsm, catalog, identity):
    doc = json.loads((folder / (spec["name"] + ".json")).read_bytes())
    step = clips.clip_sequence(spec, doc, commit, vsm)
    clip_command(folder, doc, commit, identity)
    require(doc["day_of_year"] == spec.get("day_of_year", doc["day_of_year"]), "wrong recorded day")
    signature = [identity["exe_sha256"]] + [doc.get(k) for k in
        ("width", "height", "day_of_year", "sky_state_input", "world_time_s", "sun_clock", "weather")]
    tracker = model_hits.TrackedParts(spec.get("track_models", []), catalog)
    observations, history, recent, latest, images = {}, {}, {}, {}, {}
    counters = Counter()
    start = None
    for n, row in enumerate(doc["frames"]):
        tick = n * step
        key = clips.clip_frame(folder, spec, doc, row, n, tick)
        images[tick] = key.pop("sha256")
        signature.append(key)
        c = row.get("cluster_geometry") or {}
        info = c.get("secondary_views")
        if not info:
            counters["missing_secondary_views"] += 1
            continue
        now, submitted = info["frame"], c["submitted_serial"]
        require(count(now) and count(submitted) and min(now, submitted) > tick, "invalid current clock")
        clocks = (now - tick, submitted - tick)
        if start is None:
            start = clocks
        require(clocks == start, "discontinuous bounded frame or camera serial")
        recent = {t: state for t, state in recent.items() if t >= tick-4}
        recent[tick] = frame_state(c, history, row, tracker, enabled)
        for kind in ("sun", "probe"):
            record = info.get(kind)
            if record is None:
                counters[kind + "_idle"] += 1
                continue
            frame = record["frame"]
            require(count(frame) and 0 <= now-frame <= min(tick, 4), "stale or pre-clip secondary frame")
            source_tick = frame - start[0]
            previous = latest.get(kind)
            if previous and frame == previous["frame"]:
                require(record == previous, "changed repeated secondary receipt")
                continue
            require(not previous or previous["frame"] < frame, "reversed secondary clock")
            latest[kind] = record
            # Never borrow the receiving draw's slot, even when it has the same ID.
            if source_tick not in recent:
                counters[kind + "_unsaved_source_tick"] += 1
            data = observe(kind, record, record.get("sources"), start[1] + source_tick,
                           enabled, recent.get(source_tick), counters)
            for view, source in data.items():
                source["delay"] = tick - source_tick
                observations[kind, source_tick, view] = source
    counters.update(tracked_models_missing=sum(tracker.missing.values()))
    return signature, observations, counters, images


def compare(a, b):
    require(a[0] == b[0], "different cameras, binary or sky")
    counts = {"sun": Counter(), "probe": Counter()}
    examples = {"sun": [], "probe": []}
    gaps = []
    camera_trims = {"sun": set(), "probe": set()}
    targets = {"sun": Counter(), "probe": Counter()}
    for key, on in a[1].items():
        kind, tick, view = key
        c = counts[kind]
        off = b[1].get(key)
        c["banked_spans"] += len(on["spans"])
        c["banked_trims"] += sum(s["count"] < s["source_count"] for s in on["spans"].values())
        if not off or not on["planes"] or off["planes"] != on["planes"]:
            c["missing_or_different_view"] += 1
            continue
        c["paired_lists"] += 1
        for obj, item in on["spans"].items():
            full = off["spans"].get(obj)
            if full is None:
                c["missing_ordinary_model"] += 1
                continue
            if same_source(item, full):
                c["verified_relocations"] += 1
            if item.get("upload") is not None:
                c["paired_uploads"] += 1
            trimmed = item["count"] < item["source_count"]
            c["paired_trimmed" if trimmed else "paired_kept"] += 1
            c["camera_sampled"] += int(item["camera_sample"])
            tracked = bool(item["tracked"]) and item["tracked"] == full["tracked"]
            c["tracked_pairs"] += int(tracked)
            if trimmed:
                registered = item["part"] is not None
                c["trimmed_registered"] += int(registered)
                c["trimmed_camera_sampled"] += int(item["camera_sample"])
                if registered and tracked:
                    targets[kind][item["tracked"]] += 1
                if item["camera_sample"]:
                    camera_trims[kind].add((tick, obj))
            if trimmed and len(examples[kind]) < 4:
                examples[kind].append(dict(source_tick=tick, view=view, serial=on["serial"],
                    control_serial=off["serial"], frame=on["frame"], control_frame=off["frame"],
                    delay=on["delay"], control_delay=off["delay"], planes=on["planes"],
                    commands=on["commands"], control_commands=off["commands"],
                    bound=on["bound"], control_bound=off["bound"],
                    span=item, control_slot=full["slot"], control_count=full["count"],
                    control_upload=full.get("upload"),
                    images=[a[3][tick], b[3][tick]]))
    for kind, c in counts.items():
        if not c["paired_trimmed"]:
            gaps.append(f"no paired trimmed model in {kind}")
    common = sorted(camera_trims["sun"] & camera_trims["probe"])
    return dict(counts=counts, examples=examples, enabled=a[2], ordinary=b[2], gaps=gaps,
                registered_tracked_trims=targets, camera_sun_probe_trim_count=len(common),
                camera_sun_probe_examples=[dict(source_tick=t, object=o) for t, o in common[:4]])


def verify(on, off):
    on, off = Path(on), Path(off)
    specs, vsm, commit, args, settings = inputs(on, True)
    require((specs, vsm, commit, args, settings) == inputs(off, False),
            "unmatched release, controls, settings or camera plan")
    results, catalog, gaps = {}, {}, []
    identity = {}
    for spec in specs:
        a = run(on, spec, True, commit, vsm, catalog, identity)
        b = run(off, spec, False, commit, vsm, catalog, identity)
        result = compare(a, b)
        results[spec["name"]] = result
        gaps.extend(spec["name"] + " " + g for g in result["gaps"])
    return dict(state="incomplete" if gaps else "observed", commit=commit, exe_sha256=identity["exe_sha256"],
                clips=results, gaps=gaps, silhouette_match=None,
                scope="Submitted ranges on equal source ticks and view planes. Camera samples are separate. "
                      "The clip does not contain shadow or probe pixels or a complete face payload.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_views")
    parser.add_argument("bank_control")
    args = parser.parse_args()
    try:
        result = verify(args.bank_views, args.bank_control)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(state="invalid", error=str(exc))))
        return 2
    print(json.dumps(result, indent=2))
    return 1 if result["gaps"] else 0


if __name__ == "__main__":
    sys.exit(main())

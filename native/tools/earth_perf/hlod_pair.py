"""Check same-camera HLOD handoffs in two completed native clips.

From native run python3 -B -m tools.earth_perf.hlod_pair COARSE COARSE_OFF.
Exit 0 for observed paired handoffs, 1 for gaps, 2 for contradictory inputs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys

from . import light_receipts as clips
from .layer_pair import projection
from .light_receipts import count, finite, flag, require
from .secondary_pair import CITY, model_hits, nanite_play
from .sun_reuse import clip_command, clip_plan


MAX_CELLS = 8192  # eo-render hlod.rs
STATES = {"Absent", "Requested", "Queued", "Resident", "Failed"}


def inputs(folder, enabled):
    nanite_play.check_log(folder / "result.log", editor=False)
    specs, vsm, (commit, args, settings) = clip_plan(folder)
    require([a for a in args if a in CITY] == [CITY[enabled]]
            and all(flag(args, k) for k in ("virtual-geometry", "shared-geometry", "nanite-pages",
                                           "nanite-lod", "cluster-view", "cluster-models"))
            and flag(args, "model-lods") is False and flag(args, "hlod") is not False,
            "wrong city camera or model controls")
    args[args.index(CITY[enabled])] = "<city>"
    return specs, vsm, commit, args, settings


def issued(far, models, gaps):
    """One eligible cell or chunk produces one command, shared by all its groups."""
    status = far["status"]
    measured = status == "measured"
    if not measured:
        require(status in ("not_issued", "ambiguous", "unattached"), "unknown far command status")
        gaps.add("far commands " + status)
    else:
        limit, total, prefix, overflow, visible, hidden = (
            far[k] for k in ("capacity", "culled_list_count", "issued_prefix",
                             "above_bound", "in_frustum", "occluded"))
        require(all(count(n) and n <= MAX_CELLS for n in (limit, total, prefix, overflow, visible, hidden))
                and visible == total + hidden and prefix == min(total, limit)
                and overflow == total - prefix, "invalid far command prefix")
        if overflow:
            gaps.add("far commands above bound")

    entries = {}
    for m in models:
        for kind in ("cell", "district_chunk"):
            entry, calls = m[kind + "_entry"], m[kind + "_commands"]
            require(entry is None or count(entry) and entry < MAX_CELLS, "invalid far entry")
            if entry is None or not measured:
                require(calls is None, "commands without measured entry")
                continue
            require(count(calls) and calls <= 1 and entries.setdefault(entry, (kind, calls)) == (kind, calls),
                    "conflicting or duplicate far commands")
    if measured:
        require(sum(n for _, n in entries.values()) <= prefix, "tracked commands exceed issued prefix")
        return not overflow
    return False


def selection(m, attached, valid):
    # cull.wgsl lod and lod_select, before frustum rejection. A command
    # for a neighbour in the same cell cannot select this building.
    bits = m["hlod_state"]
    require((count(bits) and not bits & ~0xff07) if attached else bits is None, "invalid HLOD state")
    bits = bits or 0
    cell, district, fade = (bool(bits & k) for k in (1, 2, 4))
    near = m["ready"] and m["detailed"]
    require(m["ready"] is (m["state"] == "Resident")
            and m["cell_selected"] is cell and m["district_selected"] is district
            and m["near_fade"] is fade and m["near_selected"] is (near or fade)
            and m["footprint_selected"] is (not near and not bits)
            and count(m["share_u8"]) and m["share_u8"] == bits >> 8
            and (not bits >> 8 or fade or cell and district)
            and (not fade or m["ready"] and (cell or district))
            and (not near or not bits or fade), "inconsistent HLOD selection")
    if not (cell or district):
        return "near" if near else "footprint"
    route = "fade" if fade else "far"
    if not valid or (cell and not m["cell_commands"]) or (district and not m["district_chunk_commands"]):
        return route + "_unissued"
    return route


def changes(m, previous, tick, step):
    events = m["changes"]
    last, state = tick - step, previous.get(m["id"])
    require(isinstance(events, list), "missing model state history")
    for event in events:
        at, new = event["sim_frame"], event["state"]
        require(count(at) and last < at <= tick and new in STATES and state != new,
                "stale or repeated model state change")
        last, state = at, new
    require(state == m["state"], "model state disagrees with history")
    previous[m["id"]] = state


def read(folder, spec, vsm, commit, identity):
    doc = json.loads((folder / (spec["name"] + ".json")).read_bytes())
    step = clips.clip_sequence(spec, doc, commit, vsm)
    clip_command(folder, doc, commit, identity)
    require(doc["day_of_year"] == spec.get("day_of_year", doc["day_of_year"]), "wrong recorded day")
    return doc, step


def compare(folders, spec, vsm, commit, identity, catalog):
    tracker = model_hits.TrackedParts(spec.get("track_models", []), catalog)
    require(tracker.names, "clip must track authored models")
    (doc, step), (control, _) = [read(f, spec, vsm, commit, identity) for f in folders]
    require(all(doc.get(k) == control.get(k) for k in
                ("width", "height", "day_of_year", "sky_state_input", "sun_clock", "world_time_s")),
            "different clip inputs")
    history, previous, origins, gaps = {}, [{}, {}], {}, set()
    reports = {n: dict(routes={"enabled": Counter(), "ordinary": Counter()}, views={},
                       samples={}, transitions=[]) for n in tracker.names}
    last = {}
    for i, (row, other) in enumerate(zip(doc["frames"], control["frames"])):
        tick = i * step
        keys, groups, draws, owners = [], [], {}, {}
        for side, (folder, clip, frame) in enumerate(zip(folders, (doc, control), (row, other))):
            key = clips.clip_frame(folder, spec, clip, frame, i, tick)
            key.pop("sha256")
            receipt = frame["tracked_models"]
            require(receipt["view_gated"] is True, "model streaming not view gated")
            projection(receipt["camera_view_proj"])
            keys.append((key, receipt["camera_view_proj"]))
            c = frame["cluster_geometry"]
            model_hits.registration(c, side == 0)
            serial = c["submitted_serial"]
            require(count(serial) and serial > tick and origins.setdefault(side, serial-tick) == serial-tick,
                    "discontinuous camera submission")
            coverage = c["nanite_pages"]["coverage"]
            require(coverage["frame"]["submitted_serial"] == serial and coverage["parked"] is False
                    and coverage["frame"]["diagnostics"] is True, "stale model camera coverage")
            if side == 0:
                owners = model_hits.bank_pages(c, history)
                _, draws = model_hits.selections(doc, frame, owners, history)
            models, far = receipt["models"], receipt["far_commands"]
            valid = issued(far, models, gaps)
            groups.append({})
            for m in models:
                name = m["id"]
                changes(m, previous[side], tick, step)
                require(clips.xyz(m["center"]) and finite(m["radius_m"]) and m["radius_m"] > 0,
                        "bad tracked model bounds")
                geom = tuple(m[k] for k in ("center", "radius_m", "cell_entry", "district_chunk_entry"))
                require(catalog.setdefault(("geometry", name), geom) == geom, "changed model bounds or far entries")
                route = selection(m, far["status"] != "unattached", valid)
                groups[side][name] = (route, m)
                reports[name]["routes"][("enabled", "ordinary")[side]][route] += 1
        require(keys[0] == keys[1], "unmatched view, projection or clock")
        # This join checks both placement records and the current upload,
        # including re-used bank slots. A split or registration alone is not a draw.
        targets = tracker.observe(row, other, owners, draws)
        # The first draw in a bank can be pinned even when other parts of
        # the same bank supply a measured fallback, coarse or fine level.
        submitted = {}
        c = row["cluster_geometry"]
        roster = c["roster"]
        for sample in c.get("visible_samples", ()):
            bank = (sample["id"] - roster["static_clusters"]) // roster["bank_clusters"]
            if bank not in targets or not targets[bank][1] or sample["level"] == "split":
                continue
            name, a = targets[bank][0], owners[bank]
            proof = dict(path=a["model_cook"]["path"], part=a["binding"]["part"],
                         serial=c["submitted_serial"], level=sample["level"], bank=bank, cluster=sample["id"])
            submitted.setdefault(name, []).append(proof)
        for name, report in reports.items():
            (route, m), (ordinary, ref) = (g[name] for g in groups)
            if route != ordinary or m["hlod_state"] != ref["hlod_state"]:
                report["views"].setdefault("different_selection", row["file"])
                continue
            view = dict(file=row["file"], tick=tick, states=[m["state"], ref["state"]])
            if route in ("far", "fade"):
                view["entries"] = {k: m[k+"_entry"] for k, selected in
                                   (("cell", m["cell_selected"]), ("district_chunk", m["district_selected"]))
                                   if selected}
                view["share_u8"] = m["share_u8"]
            if route == "near":
                if name not in submitted:
                    report["views"].setdefault("near_unsampled", row["file"])
                    continue
                view["sample"] = submitted[name][0]
                for proof in submitted[name]:
                    samples = report["samples"].setdefault(proof["path"], {})
                    samples.setdefault(proof["level"], dict(file=row["file"], tick=tick, sample=proof))
            report["views"].setdefault(route, view)
            if route == "far" and not m["ready"] and not ref["ready"]:
                report["views"].setdefault("cold_far", view)
            if route not in ("near", "far"):
                continue
            if name in last and last[name][0] != route:
                old, before = last[name]
                report["transitions"].append(dict(direction=old + "_to_" + route, before=before, after=view))
            last[name] = route, view

    for name, report in reports.items():
        report["identity"] = catalog[name]
        if not report["transitions"]:
            gaps.add(name + " lacks a paired issued far command and sampled near transition")
    return dict(models=reports, frames=len(doc["frames"]), gaps=sorted(gaps))


def verify(on, off):
    folders = Path(on), Path(off)
    specs, vsm, commit, args, settings = inputs(folders[0], True)
    require((specs, vsm, commit, args, settings) == inputs(folders[1], False),
            "unmatched release, controls, settings or camera plan")
    identity, catalog = {}, {}
    reports = {s["name"]: compare(folders, s, vsm, commit, identity, catalog) for s in specs}
    gaps = [n + " " + gap for n, r in reports.items() for gap in r["gaps"]]
    return dict(state="incomplete" if gaps else "observed", commit=commit, exe_sha256=identity["exe_sha256"],
                clips=reports, gaps=gaps, silhouette_match=None,
                scope="Paired HLOD selections and submitted cells or chunks. Near samples are enabled-side "
                      "cluster draws with matched ordinary selection. No per-building pixel or silhouette proof.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse")
    parser.add_argument("coarse_off")
    args = parser.parse_args()
    try:
        result = verify(args.coarse, args.coarse_off)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(state="invalid", error=str(exc))))
        return 2
    print(json.dumps(result, indent=2))
    return 1 if result["gaps"] else 0


if __name__ == "__main__":
    sys.exit(main())

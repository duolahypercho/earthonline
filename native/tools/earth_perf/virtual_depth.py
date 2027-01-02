"""Compare virtual sun tile depths from matched native posed-cull and full-list clips.

From native/ run python3 -m tools.earth_perf.virtual_depth CULLED FULL [--ordinary CASCADES].
The optional third arm checks EO_VSM_RECEIVER_EVIDENCE=1 on the same release and clip.
Use --light-samples --scene-light-capture --rt-gi --no-restir-di --no-rt-shadows
--no-dynamic-res --no-sun-clipmap --no-keep-sun-pages on all arms. CASCADES keeps
--posed-page-cull and disables virtual maps. Use the same EO_LIGHT_SAMPLES UV file.
Exit 0 reports measurements (including differences), 1 partial coverage, 2 invalid data.
"""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import struct
import sys

from . import layer_pair as layers
from . import sun_casters as casters
from . import sun_reuse as sun
from .light_receipts import address, checked_geometry, count, digest, finite, flag, require, surface, xyz


KIND = "virtual_sun"
BORDER = 4
EMPTY_SHA256 = digest(b"")


def inputs(folder, role):
    specs, mode, profile = casters.inputs(folder, role)
    args = profile[2]
    require(all(flag(args, name) is True for name in ("cluster-view", "bounded-draws"))
            and flag(args, "indirect-count") is False and "--no-count-emulation" not in args,
            "expected bounded cluster clip with emulated counts")
    return specs, mode, profile


def hex_digest(value, size):
    return isinstance(value, str) and len(value) == size and all(c in "0123456789abcdef" for c in value)


def check_agent_poses(args, docs):
    """The initial placement fingerprint precedes warmup and cannot identify a saved draw."""
    agents = [doc.get("agents") for doc in docs]
    require(all(isinstance(a, dict) and type(a.get("on")) is bool for a in agents),
            "capture lock missing agent state")
    enabled = agents[0]["on"]
    requested = flag(args, "agents")
    require(all(a["on"] is enabled for a in agents) and requested in (None, enabled),
            "capture lock agent state mismatch")
    frames = [doc["frames"] for doc in docs]
    if not enabled and not any("agent_pose" in row for rows in frames for row in rows):
        return None  # Historical agent-off captures had no per-draw receipts.

    require(frames[0] and all(len(rows) == len(frames[0]) for rows in frames),
            "capture lock unmatched agent pose schedule")
    result = dict(state="submitted" if enabled else "disabled", matched_draws=len(frames[0]))
    diagnostic = ""
    if enabled:
        initial = [a.get("pose_digest") for a in agents]
        require(all(d is None or hex_digest(d, 16) for d in initial), "invalid initial agent pose digest")
        result.update(initial_pose_digests=initial,
                      initial_poses_match=None if None in initial else len(set(initial)) == 1)
        diagnostic = f" (initial pose digests {initial})"
        require(all(a.get("ready") is True and a.get("sync_capture") is True
                    and count(a.get("feed_late_steps")) and a["feed_late_steps"] == 0 for a in agents),
                f"capture lock agent placement was not synchronized{diagnostic}")

    last = None
    for rows in zip(*frames):
        tick = rows[0]["sim_frame"]
        baseline = None
        for arm, row in enumerate(rows):
            pose = row.get("agent_pose")
            where = f"at tick {tick} arm {arm + 1}{diagnostic}"
            require(row["sim_frame"] == tick and isinstance(pose, dict),
                    f"missing or unmatched capture lock agent pose {where}")
            if not enabled:
                require(pose == {"state": "disabled"}, f"invalid disabled agent pose {where}")
                continue
            clock = pose.get("sim_time_s")
            require(pose.get("state") == "submitted" and pose.get("feed_current") is True
                    and count(pose.get("count")) and hex_digest(pose.get("sha256"), 64)
                    and (pose["count"] == 0) == (pose["sha256"] == EMPTY_SHA256),
                    f"invalid or stale submitted agent pose {where}")
            require(finite(clock) and clock >= 0 and finite(row.get("sun_sim_time_s"))
                    and clock == row["sun_sim_time_s"] and (last is None or clock > last),
                    f"unmatched agent pose clock {where}")
            current = clock, pose["count"], pose["sha256"]
            require(baseline is None or current == baseline,
                    f"different submitted agent poses {where}, (time, count, sha256) {baseline} vs {current}")
            baseline = current
        if enabled:
            last = baseline[0]
    return result


def check_camera_phase(docs):
    schedules = [d["frames"] for d in docs]
    if not any("camera_phase" in r for frames in schedules for r in frames):
        return None
    require(all(len(f) == len(schedules[0]) for f in schedules), "camera phase schedule mismatch")
    origin = None
    for rows in zip(*schedules):
        tick = rows[0]["sim_frame"]
        for r in rows:
            phase = r.get("camera_phase")
            require(isinstance(phase, dict) and r["sim_frame"] == tick and count(tick),
                    f"missing camera phase at tick {tick}")
            period, frame, jitter = (phase.get(k) for k in ("period", "frame", "jitter_ndc"))
            require(count(period) and period > 1 and count(frame) and frame < period
                    and isinstance(jitter, list) and len(jitter) == 2 and all(map(finite, jitter)),
                    f"invalid camera phase at tick {tick}")
            current = (period, (frame - tick) % period)
            if origin is None:
                origin = current
            require(origin == current and jitter == rows[0]["camera_phase"]["jitter_ndc"],
                    f"unmatched camera phase or jitter at tick {tick}")
    return dict(period=origin[0], initial_phase=origin[1], matched_draws=len(schedules[0]))


def check_capture_lock(args, docs):
    """A fixed view can finish settling without ever obtaining its requested pack lock."""
    if "--capture-lock" not in args:
        return None
    require(args.count("--capture-lock") == 1 and "--no-capture-lock" not in args,
            "ambiguous capture lock controls")
    baseline = None
    for doc in docs:
        start = doc.get("settle_at_start")
        require(isinstance(start, dict) and start.get("settled") is True
                and all(count(start.get(k)) and start[k] == 0 for k in ("stale_left", "uploads_pending")),
                "capture lock started with unsettled streaming")
        lock = start.get("lock")
        require(isinstance(lock, dict) and lock.get("locked") is True and lock.get("flushed") is True
                and all(count(lock.get(k)) for k in ("stable_rounds_needed", "stable_rounds", "rounds"))
                and 0 < lock["stable_rounds_needed"] <= lock["stable_rounds"] <= lock["rounds"],
                "capture lock did not hold")
        pack_digest = lock.get("pack_digest")
        require(hex_digest(pack_digest, 16), "invalid capture lock pack digest")
        # Compare the actual lists too. The native fingerprint includes both
        # resident lists and the counts deferred under arena pressure.
        packs = []
        for kind in ("kit", "street"):
            require(kind + "_packs" in start and kind + "_deferred" in start,
                    f"missing capture lock {kind} packs")
            rows, deferred = start[kind + "_packs"], start[kind + "_deferred"]
            require((rows is None and deferred is None) or
                    (count(deferred) and isinstance(rows, list) and all(
                        isinstance(row, list) and len(row) == 3 and count(row[0]) and count(row[1])
                        and (count(row[2]) if kind == "kit" else type(row[2]) is bool) for row in rows)),
                    f"invalid capture lock {kind} packs")
            packs.append((rows, deferred))
        current = pack_digest, packs
        require(baseline is None or current == baseline, "different capture lock packs or digest")
        baseline = current
        # A clip can keep drawing after the lock ends. Animated agents can
        # upload bytes on a settled draw, so inspect the streaming queue.
        for row in doc["frames"]:
            require(row.get("streaming_settled") is True and count(row.get("uploads_pending"))
                    and row["uploads_pending"] == 0,
                    f"capture lock lost streaming stability at tick {row['sim_frame']}")
    result = dict(pack_digest=baseline[0], arms=len(docs), saved_frames_per_arm=len(docs[0]["frames"]))
    phase = check_camera_phase(docs)
    if phase is not None:
        result["camera_phase"] = phase
    poses = check_agent_poses(args, docs)
    if poses is not None:
        result["agent_poses"] = poses
    return result


def submission(row, layer, posed):
    """Join the private copy to this draw. The ordinary async receipt describes an older draw."""
    pages = row["virtual_shadow_maps"]
    proof = layer["vsm"]
    layout = pages["layout"]
    table = pages["clipmap_table" if layout == "clipmap" else "c0_table"]
    require(pages["active"] is True and proof["layout"] == layout and proof["table"] == table
            and xyz(table["forward"]) and layer["view_projection_columns"] == table["view_proj_columns"],
            "unmatched virtual table or C0 projection")
    layers.projection(layer["view_projection_columns"])
    width, tile = layer["width"], proof["tile_px"]
    require(count(width) and count(layer["height"]) and width == layer["height"] <= 8192
            and count(tile) and 2*BORDER < tile == width//4 == pages["tile_px"]
            and pages["atlas_bytes"] == 2*width*width and count(proof["border_px"])
            and proof["border_px"] == BORDER
            and layer["depth_format"] == "Depth16Unorm" and layer["reversed_z"] is False
            and finite(layer["clear_depth"]) and layer["clear_depth"] == 1
            and layer.get("color_format") is None and "raw" not in layer,
            "invalid virtual depth layout")
    slots = sun.page_keys(table, pages)
    receipt = proof["caster_feedback"]
    mask = proof["overflow_mask"]
    draws = receipt["redraw_commands"]
    require(all(count(receipt[k]) and receipt[k] == table[k] for k in ("owner", "serial"))
            and count(mask) and mask == receipt["cascade_fallback"]
            and table.get("overflow_mask") in (None, mask)
            and pages["caster_capacity_per_page"] == 512 and len(draws) == 8
            and all(map(count, draws)) and mask == sum(1 << i for i, n in enumerate(draws) if n > 512),
            "stale same-submit caster receipt or wrong overflow mask")
    # A full feedback ring does not invalidate a separate same-submit copy.
    # Check the source against the active slot assignment, never a delayed table.
    src = receipt["source_classes"]
    require(type(table["feedback_recorded"]) is bool
            and all(src[k] == table[k] for k in ("eye", "axes", "origin", "span_m", "static_redraw_mask"))
            and sorted(table["cell_slots"]) == sorted([c, i] for i, c in enumerate(src["slot_cells"]) if c is not None),
            "wrong same-submit caster source")
    counts = casters.classify(receipt, layout, posed, None)
    clock = dict(sim_frame=layer["sim_frame"], frame=layer["frame"], serial=layer["serial"],
                 owner=table["owner"], table_serial=table["serial"], source_epoch=table["source_epoch"],
                 overflow_mask=mask, caster_counts=counts, sha256=layer["depth"]["sha256"],
                 evaluated_mask=src["prop_evaluated_mask"] | src["agent_evaluated_mask"])
    return layer, {cell: slot for slot, cell in slots.items()}, clock


def collect(spec, doc, posed):
    keys = layers.schedule(spec, doc, virtual=True)
    saved, seen = {}, set()
    first = {}
    clocks = None
    for row in doc["frames"]:
        tick = row["sim_frame"]
        records = row.get("secondary_layers", [])
        require(isinstance(records, list), "invalid layer list")
        c = row.get("cluster_geometry") or {}
        views = c.get("secondary_views")
        if views:
            frame, serial = views["frame"], c["submitted_serial"]
            require(count(frame) and count(serial) and min(frame, serial) > tick,
                    "invalid clip submission clocks")
            offsets = (frame - tick, serial - tick)
            require(clocks is None or offsets == clocks, "discontinuous clip submission clocks")
            clocks = offsets
            if row["virtual_shadow_maps"]["active"]:
                for key in keys:
                    if key[0] == KIND and key[2] <= tick <= key[3]:
                        first.setdefault(key, tick)
        for layer in records:
            kind, view, start, end = key = layers.request(layer["request"], virtual=True)
            require(key in keys and key not in seen and start <= tick <= end
                    and count(layer["sim_frame"]) and layer["sim_frame"] == tick
                    and layer["kind"] == kind and count(layer["view"]) and layer["view"] == view,
                    "duplicate, mistimed or unsolicited layer")
            seen.add(key)
            if kind != KIND:
                continue
            require(views and first.get(key) == tick and count(layer["frame"])
                    and layer["frame"] == views["frame"] and count(layer["serial"])
                    and layer["serial"] == c["submitted_serial"], "wrong or late virtual submission")
            saved[key] = submission(row, layer, posed)
    missing = doc.get("missing_secondary_layers", [])
    require(isinstance(missing, list) and [layers.request(q, virtual=True) for q in missing]
            == [k for k in keys if k not in seen], "unaccounted virtual layer schedule")
    return [key for key in keys if key[0] == KIND], saved


def atlas(folder, image):
    # Fully consume once to authenticate even unmatched or overflowed tiles.
    codes = array("H", (v for v, in layers.pixels(folder, image, "depth")))
    require(len(codes) == image["width"] * image["height"], "invalid atlas extent")
    return memoryview(codes)


def interior(depth, width, tile, slot, posed):
    left = (slot % 4)*tile + BORDER
    top = (slot//4 + 2*posed)*tile + BORDER
    side = tile - 2*BORDER
    for row in range(top, top + side):
        begin = row*width + left
        yield from depth[begin:begin + side]


def terrain_depth(image, slot, covered):
    """Only a freshly cleared static tile can witness exclusive terrain depth."""
    receipt = image["vsm"]["caster_feedback"]
    src = receipt["source_classes"]
    classes = src["static"]
    bit = 1 << slot
    if set(classes) != set(casters.STATIC):
        return dict(state="unknown_classes")
    if not src["static_redraw_mask"] & bit:
        return dict(state="retained")
    if not (receipt["redraw_commands"][slot] and classes["terrain"]["accepted"] & bit):
        return dict(state="no_terrain")
    if any(row["candidates"] & bit for name, row in classes.items() if name != "terrain"):
        return dict(state="mixed")
    return dict(state="observed" if covered else "clear", pixels=covered)


def compare(folders, key, saved):
    _, _, start, end = key
    pair = [arm.get(key) for arm in saved]
    row = dict(start=start, end=end, culled=pair[0] and pair[0][2], full=pair[1] and pair[1][2])
    images = [entry[0] if entry else None for entry in pair]
    data = [atlas(folder, image) if image else None for folder, image in zip(folders, images)]
    if not all(pair):
        return dict(row, gap="missing virtual depth")
    a, b = images
    if a["sim_frame"] != b["sim_frame"]:
        return dict(row, gap="different refresh ticks")
    ta, tb = [image["vsm"]["table"] for image in images]
    if ta["source_epoch"] != tb["source_epoch"]:
        return dict(row, gap="different shadow source epochs")
    if (any(a[k] != b[k] for k in ("width", "height", "view_projection_columns"))
            or any(ta[k] != tb[k] for k in ("axes", "span_m", "eye", "forward"))):
        return dict(row, gap="different sun projection or view")

    tile = a["vsm"]["tile_px"]
    side = tile - 2*BORDER
    info = dict(width=side, height=side, depth_format="Depth16Unorm", clear_depth=1, reversed_z=False)
    on, full = pair[0][1], pair[1][1]
    excluded = [{cell for cell, slot in cells.items() if meta["overflow_mask"] & (1 << slot)}
                for _, cells, meta in pair]
    shared = sorted((on.keys() & full.keys()) - excluded[0] - excluded[1])
    row.update(layout=a["vsm"]["layout"], tile_px=tile,
               missing_cells=sorted(full.keys() - on.keys()), extra_cells=sorted(on.keys() - full.keys()),
               overflow_cells=dict(culled=sorted(excluded[0]), full=sorted(excluded[1])),
               compared_cells=len(shared), cells=[])
    if not shared:
        return dict(row, gap="no common valid world cells")
    for cell in shared:
        slots = [on[cell], full[cell]]
        sample = dict(world_cell=cell, culled_slot=slots[0], full_slot=slots[1],
                      culling_evaluated=bool(row["culled"]["evaluated_mask"] & (1 << slots[0])))
        for posed, name in enumerate(("static", "posed")):
            values = [interior(depth, a["width"], tile, slot, posed) for depth, slot in zip(data, slots)]
            sample[name] = layers.depth_stats(info, zip(*values))
        sample["terrain_depth"] = {
            role: terrain_depth(image, slot, sample["static"][field])
            for image, slot, role, field in zip(images, slots, ("culled", "full"),
                                                ("trimmed_covered", "ordinary_covered"))
        }
        row["cells"].append(sample)
    return row


def receiver_frames(doc):
    """Only a composite winner can identify the surface that used the sun result."""
    size = [doc["width"], doc["height"]]
    args = doc["command_line"]
    require(all(flag(args, k) is True for k in ("scene-light-capture", "light-samples", "rt-gi"))
            and all(flag(args, k) is False for k in ("restir-di", "rt-shadows", "dynamic-res", "sun-clipmap"))
            and flag(args, "vsm-compact-receivers") is not True, "wrong sun receiver controls")
    frames, stamp = {}, None
    for row in doc["frames"]:
        lights = row.get("light_samples") or {}
        record = lights.get("sun_receivers")
        if not record:
            continue
        tick, frame = row["sim_frame"], lights["frame"]
        uv = lights["uv"]
        # The requested city cluster feedback and sample begin both advance
        # once per encoded city frame, including warm-up. Bind the independent clocks.
        submitted = row["cluster_geometry"]["submitted_serial"]
        require(count(submitted) and count(frame) and submitted == frame > tick
                and count(record["scene_frame"]) and record["scene_frame"] == frame
                and 1 <= len(uv) <= 32 and all(len(p) == 2 and all(finite(v) and 0 <= v <= 1 for v in p)
                                              for p in uv), "stale sun frame or invalid receiver coordinates")
        require(stamp is None or stamp == (frame-tick, uv), "sun receiver clock or coordinates changed")
        stamp = frame-tick, uv
        if record["state"] == "unavailable":
            require(record["reason"] and "samples" not in record, "unavailable sun record carries samples")
            continue
        taps = record["samples"]
        require(record["state"] == "recorded" and record["capacity"] == 8 and record["size"] == size
                and len(taps) == len(uv), "wrong sun receiver extent")
        pixels = set()
        for i, (tap, coord) in enumerate(zip(taps, uv)):
            pixel = address(coord, size)
            xy = tuple(2*min(p//2, max(0, n//2-1)) for p, n in zip(pixel, size))
            require(all(map(count, tap["full_xy"])) and tuple(tap["full_xy"]) == xy and xy not in pixels
                    and count(tap["candidates"]), "wrong or duplicate sun receiver pixel")
            pixels.add(xy)
            if tap["state"] in ("no_composite_sample", "glass_excluded", "candidate_overflow",
                                "unsupported_people", "no_matching_fragment", "ambiguous_fragment",
                                "no_inline_sun", "multiple_sun_calls", "no_c0_visibility"):
                require("rejected_mask" not in tap, "unobserved receiver claims a rejection")
                continue
            require(1 <= tap["candidates"] <= 8 and tap["class"] in ("opaque", "props")
                    and xyz(tap["world_m"]) and xyz(tap["geometric_normal"])
                    and any(tap["geometric_normal"]) and surface(tap) is not None
                    and all(finite(tap[k]) and -1e-5 <= tap[k] <= 1.00001 for k in
                            ("cascade_visibility", "mixed_visibility", "visibility", "sun_strength"))
                    and tap["sun_strength"] > 0, "invalid sun receiver")
            checked_geometry(tap, lights, i)
            slots = [s for s in (tap["fine_slot"], tap["coarse_slot"]) if s is not None]
            mask, rejected = tap["overflow_mask"], tap["rejected_mask"]
            require(all(count(s) and s < 8 for s in slots) and len(set(slots)) == len(slots)
                    and count(mask) and mask < 256 and count(rejected), "invalid sun receiver slots")
            visited = sum(1 << s for s in slots)
            if flag(args, "virtual-shadow-maps"):
                state = ("no_page_address" if not visited else "page_address" if not rejected
                         else "overflow_cascade" if rejected == visited else "partial_overflow")
            else:
                require(not visited and not mask, "ordinary control has virtual slots")
                state = "ordinary_cascade"
            require(tap["state"] == state and rejected == visited & mask, "inconsistent biased sun rejection")
        frames[tick] = record
    return stamp and stamp[1], frames


def fallback_pairs(name, docs, saved):
    points, frames = zip(*(receiver_frames(doc) for doc in docs))
    grids = [p for p in points if p is not None]
    require(all(p == grids[0] for p in grids), "unmatched sun receiver coordinates")
    counts, observations = Counter(), []
    for role, captures, samples in zip(("culled", "full"), saved, frames):
        for image, slots, proof in captures.values():
            tick = image["sim_frame"]
            if tick not in samples or tick not in frames[2]:
                counts["unavailable_captures"] += 1
                continue
            active, control = samples[tick], frames[2][tick]
            # Reject a mask inferred from delayed votes or a different draw.
            levels = {slot: cell[0] for cell, slot in slots.items()}
            for a, b in zip(active["samples"], control["samples"]):
                if "rejected_mask" not in a:
                    continue
                require(a["overflow_mask"] == proof["overflow_mask"]
                        and all(s is None or levels.get(s) == level
                                for level, s in enumerate([a["fine_slot"], a["coarse_slot"]])),
                        "sun lookup disagrees with same-submit caster table")
                if a["state"] != "overflow_cascade":
                    counts[a["state"]] += 1
                    continue
                counts["rejected_receivers"] += 1
                if b["state"] != "ordinary_cascade" or any(a[k] != b[k] for k in
                        ("full_xy", "class", "world_m", "geometric_normal", "depth",
                         "normal_rgb10", "response", "sun_strength")):
                    counts["unmatched_surface"] += 1
                    continue
                # A different mixed result can be hidden by the final fade.
                # Both the sampled location and the returned sun term must
                # agree. The near cascade lies before the distant fade.
                expected = 1 - a["sun_strength"] * (1 - a["cascade_visibility"])
                error = max(abs(a["visibility"] - expected), abs(b["visibility"] - expected),
                            abs(a["cascade_visibility"] - a["mixed_visibility"]),
                            abs(b["cascade_visibility"] - b["mixed_visibility"]),
                            abs(a["cascade_visibility"] - b["cascade_visibility"]),
                            abs(a["visibility"] - b["visibility"]))
                passed = error <= 2**-22
                counts["confirmed" if passed else "disagreed"] += 1
                observations.append(dict(clip=name, side=role, sim_frame=tick,
                    scene_frame=active["scene_frame"], control_frame=control["scene_frame"],
                    owner=proof["owner"], table_serial=proof["table_serial"], xy=a["full_xy"],
                    rejected_mask=a["rejected_mask"], cascade=a["cascade_visibility"],
                    mixed=a["mixed_visibility"], returned=a["visibility"], ordinary=b["visibility"],
                    max_abs_error=error, agrees=passed))
    return counts, observations


def verify(culled, full, *, ordinary=None):
    roots = (Path(culled), Path(full))
    plan = inputs(roots[0], "culled")
    require(plan == inputs(roots[1], "full"), "unmatched release, camera, settings or sun controls")
    specs, mode, (commit, _, args, _) = plan
    fallback = None
    if ordinary is not None:
        ordinary = Path(ordinary)
        _, _, control = inputs(ordinary, "ordinary")
        require(mode == "two_level" and control == plan[2], "unmatched ordinary cascade release or plan")
        fallback = dict(totals=Counter(), samples=[], controls={})
    identity, reports, controls, gaps = {}, {}, {}, []
    locks = {}
    totals = Counter(compared_cells=0, paired_captures=0, evaluated_cells=0)
    depth = {kind: Counter() for kind in ("static", "posed")}
    for spec in specs:
        name = spec["name"]
        arms = [sun.inspect(folder, spec, commit, mode, identity, walking="player" in spec,
                            caster_check=casters.Receipts(posed))
                for folder, posed in zip(roots, (True, False))]
        controls[name] = sun.compare(roots[0], arms[0], roots[1], arms[1])
        docs = [json.loads((root / (name + ".json")).read_bytes()) for root in roots]
        if fallback is not None:
            off = sun.inspect(ordinary, spec, commit, "ordinary", identity, walking="player" in spec)
            require(off["fallback_frames"] == {"disabled": len(off["frames"])}, "ordinary control did not disable virtual shadows")
            fallback["controls"][name] = sun.compare(roots[0], arms[0], ordinary, off)
            docs.append(json.loads((ordinary / (name + ".json")).read_bytes()))
        lock = check_capture_lock(args, docs)
        if lock is not None:
            locks[name] = lock
        captures = [collect(spec, doc, posed) for doc, posed in zip(docs[:2], (True, False))]
        keys, saved = zip(*captures)
        require(keys[0] == keys[1], "different virtual depth schedules")
        if not keys[0]:
            gaps.append(f"{name} no virtual depth requests")
        folders = [root / name for root in roots]
        rows = [compare(folders, key, saved) for key in keys[0]]
        reports[name] = rows
        if fallback is not None:
            counts, evidence = fallback_pairs(name, docs, saved)
            fallback["totals"].update(counts)
            fallback["samples"].extend(evidence)
        for row in rows:
            totals["requests"] += 1
            for side in ("culled", "full"):
                totals[side + "_captures"] += int(row[side] is not None)
                totals[side + "_overflows"] += len(row.get("overflow_cells", {}).get(side, ()))
            for key in ("missing_cells", "extra_cells"):
                totals[key] += len(row.get(key, ()))
            if "gap" in row:
                gaps.append(f"{name} [{row['start']},{row['end']}] {row['gap']}")
                continue
            totals["paired_captures"] += 1
            totals["compared_cells"] += row["compared_cells"]
            for cell in row["cells"]:
                totals["evaluated_cells"] += int(cell["culling_evaluated"])
                for role, proof in cell["terrain_depth"].items():
                    totals[role + "_exclusive_terrain_pixels"] += proof.get("pixels", 0)
                for kind in depth:
                    depth[kind].update({k: v for k, v in cell[kind].items() if count(v)})
    if not totals["evaluated_cells"]:
        gaps.append("no matched slot evaluated posed culling")
    for kind, counts in depth.items():
        if not counts["trimmed_covered"] or not counts["ordinary_covered"]:
            gaps.append(f"{kind} depth absent from one or both arms")
    if fallback is not None:
        counts = fallback["totals"]
        fallback["state"] = "mismatch" if counts["disagreed"] else "observed" if counts["confirmed"] else "unmeasured"
        fallback["scope"] = ("Only same-draw all-rejected biased addresses on a matched C0 receiver. "
                             "Partial overflow, delayed votes and whole images cannot certify fallback. "
                             "Maximum absolute visibility difference allowed is 2^-22 (two float32 steps at one).")
        if fallback["state"] != "observed":
            gaps.append("overflow receiver parity " + fallback["state"])
    return dict(state="partial" if gaps else "observed", commit=commit, exe_sha256=identity["exe_sha256"],
                **({"overflow_fallback": fallback} if fallback is not None else {}),
                **({"capture_locks": locks} if locks else {}),
                gaps=gaps, totals=totals, depth=depth, clips=reports, whole_image_controls=controls,
                scope="World cell is [level, x, y]. Trimmed is posed-page-cull, ordinary is the full C0 list. "
                      "Both still use virtual pages. Gained and lost compare non-clear D16 texels in matched "
                      "interiors after excluding overflow on either side. Depth differences are normalized. "
                      "Exclusive terrain pixels require a fresh static tile whose only source class was terrain. "
                      "They do not measure shadowing on a particular receiver. Mixed commands do not identify "
                      "the winning caster, alpha, material or visual quality.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("culled", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("--ordinary", type=Path, help="matched disabled virtual maps with sun receiver samples")
    try:
        report = verify(**vars(parser.parse_args()))
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(report["state"] != "observed")
    except (OSError, ValueError, OverflowError, TypeError, IndexError, KeyError, AttributeError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())

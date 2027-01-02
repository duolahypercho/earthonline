"""Compare virtual sun tile depths from matched native posed-cull and full-list clips.

From native/ run python3 -m tools.earth_perf.virtual_depth CULLED FULL.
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
from .light_receipts import count, finite, flag, require, xyz


KIND = "virtual_sun"
BORDER = 4


def inputs(folder, role):
    specs, mode, profile = casters.inputs(folder, role)
    args = profile[2]
    require(all(flag(args, name) is True for name in ("cluster-view", "bounded-draws"))
            and flag(args, "indirect-count") is False and "--no-count-emulation" not in args,
            "expected bounded cluster clip with emulated counts")
    return specs, mode, profile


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


def verify(culled, full):
    roots = (Path(culled), Path(full))
    plan = inputs(roots[0], "culled")
    require(plan == inputs(roots[1], "full"), "unmatched release, camera, settings or sun controls")
    specs, mode, (commit, _, _, _) = plan
    identity, reports, controls, gaps = {}, {}, {}, []
    totals = Counter(compared_cells=0, paired_captures=0, evaluated_cells=0)
    depth = {kind: Counter() for kind in ("static", "posed")}
    for spec in specs:
        name = spec["name"]
        arms = [sun.inspect(folder, spec, commit, mode, identity, walking="player" in spec,
                            caster_check=casters.Receipts(posed))
                for folder, posed in zip(roots, (True, False))]
        controls[name] = sun.compare(roots[0], arms[0], roots[1], arms[1])
        captures = [collect(spec, json.loads((root / (name + ".json")).read_bytes()), posed)
                    for root, posed in zip(roots, (True, False))]
        keys, saved = zip(*captures)
        require(keys[0] == keys[1], "different virtual depth schedules")
        if not keys[0]:
            gaps.append(f"{name} no virtual depth requests")
        folders = [root / name for root in roots]
        rows = [compare(folders, key, saved) for key in keys[0]]
        reports[name] = rows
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
    return dict(state="partial" if gaps else "observed", commit=commit, exe_sha256=identity["exe_sha256"],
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
    try:
        report = verify(**vars(parser.parse_args()))
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(report["state"] != "observed")
    except (OSError, ValueError, OverflowError, TypeError, IndexError, KeyError, AttributeError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())

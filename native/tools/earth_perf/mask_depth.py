"""Inspect a single installed pane in two native sun mask clips.

Run from native/ with python3 -m tools.earth_perf.mask_depth MASKED SOLID.
Exit 0 reports an opening on both paths, 1 incomplete evidence, 2 invalid input.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from ..critic import window_screen as screen
from . import layer_pair as layers, sun_reuse as sun, virtual_depth as virtual
from .light_receipts import count, flag, require


SWITCH = "sun-cutout-shadows"
CLEAR = 65535


def installed(root, obj):
    log = root / "result.log"
    screen.nanite_play.check_log(log, editor=False)
    selected = []
    with log.open() as stream:
        for line in stream:
            require("window screen omitted" not in line and "window screen: no unambiguous" not in line,
                    "Omitted or ambiguous window")
            if screen.PANE_LOG not in line:
                continue
            p = json.loads(line.split(screen.PANE_LOG, 1)[1])
            require(p["selected"] is (p["object"] == obj) and (p["row"] is not None) is p["selected"],
                    "Installed window differs from the settings layer")
            if p["selected"]:
                selected.append(p)
    require(len(selected) == 1, "Missing or duplicate installed pane")
    pane, = selected
    require(count(pane["row"]) and count(pane["glass"]) and pane["row"] != pane["glass"]
            and pane["unavailable"] is None and screen.vector(pane["center"]) and screen.vector(pane["size"], 2)
            and min(pane["size"]) > 0 and screen.vector(pane["normal"]) and abs(pane["normal"][1]) < 1e-4
            and abs(math.hypot(*pane["normal"])-1) < 1e-4, "Invalid installed pane geometry")
    return pane


def inputs(root, masked):
    specs, mode, (build, camera, common, settings) = virtual.inputs(root, "culled")
    toggles = ("--"+SWITCH, "--no-"+SWITCH)
    require(sum(common.count(k) for k in toggles) == 1 and flag(common, SWITCH) is masked
            and flag(common, "uv0-maps") and flag(common, "physical-materials")
            and all(flag(common, k) is False for k in ("shadow-slope-bias", "z-stabilize")),
            "Need explicit mask contrast with unbiased raster depth and UV0 materials")
    meta = json.loads((root / "inputs.json").read_bytes())
    layer = json.loads((root / meta["layer"]["path"]).read_bytes())
    pane = installed(root, screen.pane(layer))
    return specs, mode, build, camera, [s for s in common if s not in toggles], settings, pane


def owner(status, enabled):
    n = status["layers"]
    require(status["requested"] is enabled and status["source"] == "kit albedo alpha"
            and status["restart"] is True and type(status["active"]) is bool and count(n)
            and status["slope_bias"] is False,
            "Wrong sun mask owner")
    reason = status["fallback"]
    if not enabled:
        require(not status["active"] and not n and reason == "disabled", "Stale cutout control")
    elif status["active"]:
        require(n and reason is None, "Active cutout with no layers or conflicting fallback")
    else:
        require(reason in ("pipeline unavailable", "camera cutouts unavailable",
                           "no opaque UV0 mask layers", "sun shadows inactive"), "Unknown sun mask fallback")
        return reason
    return None


def collect(spec, doc, masked):
    # The same scheduled frame must own the conventional and virtual C0 copies.
    # The virtual reader checks the complete mixed schedule and the live table.
    vk, atlas = virtual.collect(spec, doc, True)
    keys = layers.schedule(spec, doc, virtual=True)
    ordinary = [k for k in keys if k[0] == "sun"]
    require(ordinary and len(keys) == 2*len(ordinary)
            and {(0, s, e) for _, _, s, e in ordinary} == {k[1:] for k in vk}
            and all(k[1] == 0 for k in ordinary), "Expected matching C0 and virtual windows")
    rows, controls = [], {}
    for row in doc["frames"]:
        status = row["sun_cutout_shadows"]
        owner(status, masked)
        controls[row["sim_frame"]] = status
        rows.append(dict(row, secondary_layers=[layer for layer in row.get("secondary_layers", [])
                                                if layer["kind"] == "sun"]))
    absent = [q for q in doc.get("missing_secondary_layers", []) if q["kind"] == "sun"]
    c0 = layers.collect(dict(frames=rows, missing_secondary_layers=absent), ordinary, {})
    saved = {**atlas, **c0}
    for _, _, start, end in ordinary:
        direct = c0.get(("sun", 0, start, end))
        pages = atlas.get((virtual.KIND, 0, start, end))
        if direct and pages:
            require(all(direct[0][k] == pages[0][k] for k in ("frame", "sim_frame", "serial",
                                                              "view_projection_columns")),
                    "Different C0 and virtual shadow draw")
    return keys, saved, controls


def footprint(pane, matrix, width, height, cell=None, table=None):
    """Invert the pane's two projected world axes at each texel center."""
    require([c[3] for c in matrix] == [0, 0, 0, 1], "Need an orthographic shadow projection")
    n = pane["normal"]
    w, h = pane["size"]

    def project(p, point):
        q = [sum(c[i]*x for c, x in zip(matrix, p)) + point*matrix[3][i] for i in range(3)]
        if cell is None:
            return (point+q[0])*width/2, (point-q[1])*height/2, q[2]
        # residency::Key::view keeps C0 depth but snaps XY in the world
        # light basis. width and height exclude the four-pixel guards.
        level, x, y = cell
        a, b = (screen.dot(p, axis)/table["span_m"][level] for axis in table["axes"])
        return (a-point*x)*width, (point*(y+1)-b)*height, q[2]

    cx, cy, cz = project(pane["center"], 1)
    ux, uy, uz = project([n[2]*w, 0., -n[0]*w], 0)
    vx, vy, vz = project([0., h, 0.], 0)
    det = ux*vy-uy*vx
    if not det:
        return
    rx, ry = (abs(ux)+abs(vx))/2, (abs(uy)+abs(vy))/2
    for y in range(max(0, math.floor(cy-ry)), min(height, math.ceil(cy+ry))):
        for x in range(max(0, math.floor(cx-rx)), min(width, math.ceil(cx+rx))):
            dx, dy = x+.5-cx, y+.5-cy
            u, v = (dx*vy-dy*vx)/det, (dy*ux-dx*uy)/det
            z = cz + u*uz + v*vz
            if abs(u) < .5 and abs(v) < .5 and 0 <= z < 1:
                yield x, y, z*CLEAR


def measure(pane, images, codes, cell=None, slots=None):
    a = images[0]
    width, height = a["width"], a["height"]
    offsets = (0, 0)
    table = None
    if cell is not None:
        tile, table = a["vsm"]["tile_px"], a["vsm"]["table"]
        width = height = tile - 2*virtual.BORDER
        offsets = [(s//4*tile+virtual.BORDER)*a["width"] + s%4*tile+virtual.BORDER for s in slots]
    counts = Counter(projected=0, on_plane=0, opened_clear=0, revealed_farther=0,
                     nearer=0, unchanged=0, within_plane_change=0, off_plane_changed=0)
    for x, y, depth in footprint(pane, a["view_projection_columns"], width, height, cell, table):
        counts["projected"] += 1
        cut, solid = (z[offset+y*a["width"]+x] for z, offset in zip(codes, offsets))
        # Bracket the mathematical plane by the adjacent representable D16
        # codes. Do not credit an empty, nearer or unrelated solid reference.
        lo, hi = math.floor(depth), math.ceil(depth)
        if solid == CLEAR or not lo <= solid <= hi:
            counts["off_plane_changed"] += int(cut != solid)
            continue
        counts["on_plane"] += 1
        if cut == solid:
            counts["unchanged"] += 1
        elif cut == CLEAR:
            counts["opened_clear"] += 1
        elif cut > hi:
            counts["revealed_farther"] += 1
        elif cut < lo:
            counts["nearer"] += 1
        else:
            counts["within_plane_change"] += 1
    return counts


def static_possible(image, slot):
    # A reused tile can have no commands this frame. For a redrawn tile,
    # an empty or terrain-only draw cannot contain the installed model.
    src = image["vsm"]["caster_feedback"]["source_classes"]
    bit = 1 << slot
    return not src["static_redraw_mask"] & bit or any(
        v["accepted"] & bit for k, v in src["static"].items() if k != "terrain")


def compare(paths, key, pair, controls, pane):
    kind, _, start, end = key
    result = dict(kind=kind, start=start, end=end)
    # Consume the whole authenticated byte stream even on the available
    # side of a missing pair. Retain only one pair of images at a time.
    data = [virtual.atlas(path, item[0]) if item else None for path, item in zip(paths, pair)]
    if not all(pair):
        return dict(result, gap="missing saved depth")
    images = a, b = [item[0] for item in pair]
    identity = ("sim_frame", "frame", "serial", "view_projection_columns", *layers.LAYOUT)
    require(all(a[k] == b[k] for k in identity), "Mismatched shadow clocks, projection or layout")
    result.update(frame=a["frame"], serial=a["serial"], sim_frame=a["sim_frame"],
                  sha256=[image["depth"]["sha256"] for image in images],
                  status=[bank[a["sim_frame"]] for bank in controls])
    if not result["status"][0]["active"]:
        return dict(result, gap=result["status"][0]["fallback"])
    if kind == "sun":
        result["depth"] = measure(pane, images, data)
        return result
    ta, tb = [layer["vsm"]["table"] for layer in images]
    require(all(ta[k] == tb[k] for k in ("serial", "source_epoch", "axes", "eye", "forward", "span_m")),
            "Mismatched virtual shadow source")
    result.update(table_serial=ta["serial"], source_epoch=ta["source_epoch"], depth=Counter(), cells=[])
    for cell in sorted(pair[0][1].keys() | pair[1][1].keys()):
        slots = [entry[1].get(cell) for entry in pair]
        if None in slots:
            result["cells"].append(dict(world_cell=cell, slots=slots, excluded="unpaired"))
        elif any(entry[2]["overflow_mask"] & (1 << slot) for entry, slot in zip(pair, slots)):
            result["cells"].append(dict(world_cell=cell, slots=slots, excluded="overflow"))
        elif not all(static_possible(image, slot) for image, slot in zip(images, slots)):
            result["cells"].append(dict(world_cell=cell, slots=slots, excluded="no model in redraw"))
        else:
            counts = measure(pane, images, data, cell, slots)
            result["depth"].update(counts)
            result["cells"].append(dict(world_cell=cell, slots=slots, depth=counts))
    return result


def verify(masked, solid):
    roots = (Path(masked), Path(solid))
    profile = inputs(roots[0], True)
    require(profile == inputs(roots[1], False), "Mismatched pane, scoped layer, camera, release or switches")
    specs, mode, build, _, args, _, pane = profile
    locks = {}
    identity, results, gaps = {}, {}, []
    totals = {"sun": Counter(), virtual.KIND: Counter()}
    for spec in specs:
        name = spec["name"]
        paths = [root / name for root in roots]
        runs = [sun.inspect(root, spec, build, mode, identity) for root in roots]
        require(runs[0]["context"] == runs[1]["context"] and len(runs[0]["frames"]) == len(runs[1]["frames"]),
                "Unmatched clip conditions")
        for a, b in zip(*(run["frames"] for run in runs)):
            require(all(a[k] == b[k] for k in ("sim_frame", "file", "camera", "time_of_day", "lens")),
                    "Unmatched sun camera or clock")
        docs = [json.loads((root / (name+".json")).read_bytes()) for root in roots]
        lock = virtual.check_capture_lock(args, docs)
        if lock is not None:
            locks[name] = lock
        captured = [collect(spec, doc, enabled) for doc, enabled in zip(docs, (True, False))]
        keys, saved, controls = zip(*captured)
        require(keys[0] == keys[1], "Mismatched sun layer schedules")
        results[name] = rows = []
        for tick, status in controls[0].items():
            if not status["active"]:
                gaps.append(f'{name} tick {tick}: {status["fallback"]}')
        for key in keys[0]:
            row = compare(paths, key, [bank.get(key) for bank in saved], controls, pane)
            rows.append(row)
            if "gap" in row:
                gaps.append(f'{name} {key}: {row["gap"]}')
            else:
                totals[key[0]].update(row["depth"])
    for kind, depth in totals.items():
        if not depth["on_plane"]:
            gaps.append(f"{kind}: no sampled solid depth on the pane")
        elif not (depth["opened_clear"] + depth["revealed_farther"]):
            gaps.append(f"{kind}: no resolved opening")
        if depth["nearer"]:
            gaps.append(f"{kind}: nearer depths require inspection")
    return dict(state="partial" if gaps else "observed", gaps=gaps, build=build, pane=pane, clips=results,
                **({"capture_locks": locks} if locks else {}),
                totals=totals, scope="Counts are projected texel centers per capture and virtual level. "
                "A solid reference on the plane followed by clear or farther depth is consistent with "
                "an opening. It cannot identify the exact caster, alpha coverage or sub-texel holes. "
                "The virtual path uses matched static page interiors only. Off-plane changes earn no credit.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masked", type=Path)
    parser.add_argument("solid", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.masked, args.solid)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError) as exc:
        print(f"Invalid sun mask pair: {exc}", file=sys.stderr)
        return 2
    return int(result["state"] != "observed")


if __name__ == "__main__":
    raise SystemExit(main())

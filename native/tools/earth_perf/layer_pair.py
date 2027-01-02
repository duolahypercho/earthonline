"""Compare saved directional shadow cascades and probe faces from two native clips.

Run python3 -m earth_perf.layer_pair BANK_VIEWS BANK_CONTROL from native/tools.
Exit 0 for observed measurements, 1 for incomplete coverage and 2 for invalid inputs.
"""
import argparse
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import struct
import sys

from . import secondary_pair as secondary
from .light_receipts import count, finite, require


FORMATS = {"Depth16Unorm": "<H", "Depth32Float": "<f", "Rgba16Float": "<4e"}
LAYOUT = ("width", "height", "depth_format", "clear_depth", "reversed_z", "color_format")


def request(q, *, virtual=False):
    require(isinstance(q, dict) and set(q) == {"kind", "view", "start", "end"}, "invalid layer request")
    kind, view, start, end = (q[k] for k in ("kind", "view", "start", "end"))
    limits = {"sun": 3, "probe": 6}
    if virtual:
        limits["virtual_sun"] = 1
    require(kind in limits and all(map(count, (view, start, end)))
            and view < limits[kind] and start <= end, "invalid secondary view or interval")
    return kind, view, start, end


def schedule(spec, doc, *, virtual=False):
    if "secondary_layers" not in spec:
        return []
    items = spec["secondary_layers"]
    require(isinstance(items, list) and 1 <= len(items) <= 12, "expected 1 to 12 secondary layers")
    ticks = math.floor(doc["sequence"]["seconds"] * 60 + .5)
    step = doc["frames"][1]["sim_frame"]
    keys = []
    for item in items:
        kind, view, start, end = key = request(item, virtual=virtual)
        require(end <= ticks and (start+step-1)//step*step <= end, "no saved tick in layer interval")
        require(not any((kind, view) == (k, v) and start <= b and a <= end for k, v, a, b in keys),
                "overlapping layer requests")
        keys.append(key)
    return keys


def projection(matrix):
    require(isinstance(matrix, list) and len(matrix) == 4
            and all(isinstance(c, list) and len(c) == 4 and all(map(finite, c)) for c in matrix),
            "invalid projection columns")
    # Reject singular views, without inventing an epsilon for a valid lens.
    m = [list(struct.unpack("<4f", struct.pack("<4f", *c))) for c in matrix]
    for i in range(4):
        pivot = max(range(i, 4), key=lambda j: abs(m[j][i]))
        m[i], m[pivot] = m[pivot], m[i]
        require(m[i][i] and math.isfinite(m[i][i]), "singular projection")
        for j in range(i+1, 4):
            scale = m[j][i] / m[i][i]
            for k in range(i+1, 4):
                m[j][k] -= scale * m[i][k]


def collect(doc, keys, observations):
    saved = {}
    saved_ticks = {row["sim_frame"] for row in doc["frames"]}
    for row in doc["frames"]:
        tick = row["sim_frame"]
        records = row.get("secondary_layers", [])
        require(isinstance(records, list), "invalid saved layers")
        for layer in records:
            kind, view, start, end = key = request(layer["request"])
            require(key in keys and key not in saved and start <= tick <= end
                    and count(layer["sim_frame"]) and layer["sim_frame"] == tick
                    and layer["kind"] == kind and count(layer["view"]) and layer["view"] == view,
                    "duplicate, unrequested or mistimed layer")
            current = row["cluster_geometry"]
            require(count(layer["frame"]) and layer["frame"] == current["secondary_views"]["frame"]
                    and count(layer["serial"]) and layer["serial"] == current["submitted_serial"],
                    "layer not from saved submission")
            source = observations.get((kind, tick, view))
            if source:
                require(source["frame"] == layer["frame"] and source["serial"] == layer["serial"],
                        "delayed list and saved layer disagree")
            else:
                require(not any((k, t) == (kind, tick) for k, t, _ in observations),
                        "saved view absent from submitted list")
            require(not any((k, v) == (kind, view) and start <= t < tick
                            for k, t, v in observations if t in saved_ticks),
                    "layer missed an earlier rendered tick")
            projection(layer["view_projection_columns"])
            probe = kind == "probe"
            require(all(count(layer[k]) and 0 < layer[k] <= 8192 for k in ("width", "height"))
                    and layer["depth_format"] == ("Depth32Float" if probe else "Depth16Unorm")
                    and layer["reversed_z"] is probe and finite(layer["clear_depth"])
                    and layer["clear_depth"] == int(not probe), "invalid layer layout")
            require(layer["color_format"] == ("Rgba16Float" if probe else None)
                    and ("raw" in layer) == probe, "wrong layer channels")
            # The native copy shares one staging allocation, each row padded to 256 bytes.
            pitch = sum((layer["width"]*bpp+255)//256*256 for bpp in ((4, 8) if probe else (2,)))
            require(pitch * layer["height"] <= 8192*8192*2, "unsupported layer copy extent")
            saved[key] = (layer, source)
    missing = doc.get("missing_secondary_layers", [])
    require(isinstance(missing, list) and [request(q) for q in missing] == [k for k in keys if k not in saved],
            "unaccounted or contradictory layer schedule")
    return saved


def pixels(folder, layer, channel):
    """Stream one tightly packed native file. Exhaust both streams to check both digests."""
    stamp = layer[channel]
    name = f"layer-{layer['sim_frame']:04}-{layer['kind']}-{layer['view']}-{channel}.bin"
    fmt = layer["depth_format" if channel == "depth" else "color_format"]
    decoder = struct.Struct(FORMATS[fmt])
    size = layer["width"] * layer["height"] * decoder.size
    path = folder / name
    require(stamp["file"] == name and count(stamp["bytes"]) and stamp["bytes"] == size
            and not folder.is_symlink() and not path.is_symlink() and path.is_file()
            and path.stat().st_size == size, "wrong layer filename or byte extent")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
            if fmt == "Depth16Unorm":
                yield from decoder.iter_unpack(block)
            elif channel == "depth":
                for sample in decoder.iter_unpack(block):
                    require(0 <= sample[0] <= 1, "invalid layer depth")
                    yield sample
            else:
                for sample in decoder.iter_unpack(block):
                    require(all(map(math.isfinite, sample)), "non-finite probe color")
                    yield sample
    require(digest.hexdigest() == stamp["sha256"], "wrong layer digest")


def paired(folders, layers, channel):
    streams = [pixels(folder, layer, channel) for folder, layer in zip(folders, layers)]
    for a, b in zip_longest(*streams):
        require(a is not None and b is not None, "unequal layer lengths")
        yield a, b


def depths(folders, layers):
    samples = ((a, b) for (a,), (b,) in paired(folders, layers, "depth"))
    return depth_stats(layers[0], samples)


def depth_stats(info, samples):
    """Reduce aligned depth codes, either a whole image or one remapped tile interior."""
    scale = 65535 if info["depth_format"] == "Depth16Unorm" else 1
    clear = info["clear_depth"] * scale
    width = info["width"]
    gained = lost = shared = nearer = farther = 0
    peak = 0
    examples = {}
    i = -1
    for i, (a, b) in enumerate(samples):
        if a == clear and b == clear:
            continue
        if a == clear:
            lost += 1
            reason = "lost"
        elif b == clear:
            gained += 1
            reason = "gained"
        else:
            shared += 1
            if a == b:
                continue
            if (a > b) == info["reversed_z"]:
                nearer += 1
            else:
                farther += 1
            if abs(a-b) <= peak:
                continue
            peak = abs(a-b)
            reason = "max_abs_delta"
        if reason == "max_abs_delta" or reason not in examples:
            examples[reason] = dict(xy=[i % width, i // width], trimmed=a/scale, ordinary=b/scale)
    total = width * info["height"]
    require(i + 1 == total, "wrong depth sample count")
    return dict(pixels=total, trimmed_covered=shared+gained, ordinary_covered=shared+lost,
                both_clear=total-shared-lost-gained, gained=gained, lost=lost,
                silhouette_changes=lost+gained, both_covered=shared, depth_changes=nearer+farther,
                nearer=nearer, farther=farther, max_abs_depth_delta=peak/scale if shared else None,
                examples=examples)


def colors(folders, layers):
    changed, maxima, channels = 0, [0.]*4, [0]*4
    gained = lost = shared = 0
    for a, b in paired(folders, layers, "raw"):
        # probe_fill.wgsl replaces texels below this alpha with analytic sky.
        if a[3] >= .5 and b[3] >= .5:
            shared += 1
        elif a[3] >= .5:
            gained += 1
        elif b[3] >= .5:
            lost += 1
        if a != b:
            changed += 1
            for i, (x, y) in enumerate(zip(a, b)):
                channels[i] += x != y
                maxima[i] = max(maxima[i], abs(x-y))
    return dict(changed_pixels=changed, changed_rgba=channels, max_abs_rgba=maxima,
                before_sky=dict(trimmed_covered=shared+gained, ordinary_covered=shared+lost,
                                gained=gained, lost=lost, both_covered=shared))


def clock(layer, source):
    if layer is None:
        return None
    return dict(sim_frame=layer["sim_frame"], frame=layer["frame"], serial=layer["serial"],
                delay=source and source["delay"], commands=source and source["commands"],
                depth_sha256=layer["depth"]["sha256"], raw_sha256=layer.get("raw", {}).get("sha256"))


def compare(folders, key, saved):
    kind, view, start, end = key
    (a, on), (b, off) = [side.get(key, (None, None)) for side in saved]
    result = dict(kind=kind, view=view, start=start, end=end, trimmed=clock(a, on), ordinary=clock(b, off))
    gap = None
    if not a or not b:
        gap = "missing_layer"
    elif a["sim_frame"] != b["sim_frame"]:
        gap = "different_saved_ticks"
    elif not on or not off:
        gap = "missing_delayed_source"
    elif not on["planes"] or on["planes"] != off["planes"]:
        gap = "different_cull_planes"
    elif a["view_projection_columns"] != b["view_projection_columns"]:
        gap = "different_view_projection"
    elif any(a[k] != b[k] for k in LAYOUT):
        gap = "different_layout"
    if gap:
        # A missing view never excuses a corrupted payload on the other arm.
        for folder, layer in zip(folders, (a, b)):
            if layer:
                for channel in ("depth", "raw") if kind == "probe" else ("depth",):
                    for _ in pixels(folder, layer, channel):
                        pass
        return dict(result, gap=gap)

    # secondary.compare already validated original index spans, materials and
    # object identities on both sides for these exact source ticks and planes.
    trims = [obj for obj, item in on["spans"].items()
             if item["count"] < item["source_count"] and obj in off["spans"]]
    d = depths(folders, (a, b))
    result.update(layout={k: a[k] for k in LAYOUT}, view_projection_columns=a["view_projection_columns"],
                  paired_trimmed_objects=sorted(trims), depth=d)
    if kind == "probe":
        result["raw"] = colors(folders, (a, b))
    if not trims:
        result["gap"] = "no_paired_trimmed_model"
    elif d["both_clear"] == d["pixels"]:
        result["gap"] = "no_covered_pixel"
    return result


def verify(bank_views, bank_control):
    roots = (Path(bank_views), Path(bank_control))
    inputs = secondary.inputs(roots[0], True)
    control = secondary.inputs(roots[1], False)
    require(inputs == control, "unmatched release, controls, settings or plan")
    specs, vsm, commit, _, _ = inputs
    results, catalog, gaps = {}, {}, []
    identity = {}
    for spec, ordinary in zip(specs, control[0]):
        name = spec["name"]
        runs = [secondary.run(root, spec, enabled, commit, vsm, catalog, identity)
                for root, enabled in zip(roots, (True, False))]
        secondary.compare(*runs)
        docs = [json.loads((root / (name+".json")).read_bytes()) for root in roots]
        keys = schedule(spec, docs[0])
        require(keys == schedule(ordinary, docs[1]), "different layer schedules")
        saved = [collect(doc, keys, run[1]) for doc, run in zip(docs, runs)]
        folders = [root / name for root in roots]
        rows = [compare(folders, key, saved) for key in keys]
        results[name] = rows
        if not keys:
            gaps.append(f"{name} no layer requests")
        for row in rows:
            if "gap" in row:
                gaps.append(f"{name} {row['kind']} {row['view']} [{row['start']},{row['end']}] {row['gap']}")
    return dict(state="partial" if gaps else "observed", commit=commit, exe_sha256=identity["exe_sha256"],
                clips=results, gaps=gaps,
                scope="Only requested layers and saved ticks. Gained and lost are relative to ordinary coverage. "
                      "Clear depth defines uncovered pixels. Depth deltas are normalized device depth on common "
                      "coverage. Probe color compares all decoded RGBA pixels. Before-sky coverage uses the "
                      "native alpha >= 0.5 fill rule. A matching submitted span cannot identify the winning "
                      "pixel. No tolerance, visual quality or unsampled view verdict.")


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

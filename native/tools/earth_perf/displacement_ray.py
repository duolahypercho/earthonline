"""Match recorded static Lumen intersections to projected camera sources.

From native run python3 -B -m tools.earth_perf.displacement_ray ON/game OFF/game.
Exit 0 for observed paired sources, 1 for incomplete evidence and 2 for invalid data.
"""
import argparse
import json
import math
from pathlib import Path
import struct

from . import displacement_pair, lumen_receipts
from .light_receipts import count, finite, flag, require, xyz


def owner(sample, sources, side):
    """Join by the immutable static range, never a TLAS slot from a later draw."""
    fields = ("kind", "material", "first_index", "base_vertex", "custom", "geometry", "primitive",
              "tlas_slot", "triangle_first")
    require(all(count(sample[k]) and sample[k] < 2**32 for k in fields)
            and sample["kind"] == 9 and sample["custom"] < 1 << 23 and sample["tlas_slot"] < 8192
            and type(sample["material_layer"]) is int and type(sample["front_face"]) is bool,
            "invalid static ray geometry identity")
    first = sample["triangle_first"]
    require(first == sample["first_index"] + 3 * sample["primitive"], "wrong static triangle offset")
    matches = [p for p in sources if all(sample[k] == p[side][k]
               for k in ("material", "material_layer", "first_index", "base_vertex"))]
    require(len(matches) == 1, "static ray does not resolve to one projected material and mesh")
    pair, = matches
    row = pair[side]
    require(first + 3 <= row["first_index"] + row["index_count"], "ray primitive outside source")
    triangle = sample["triangle"]
    require(len(triangle) == 3 and all(xyz(v) and all(a <= x <= b for a, x, b in
            zip(row["min"], v, row["max"])) for v in triangle), "ray triangle outside source bounds")
    return pair


def verify_intersection(sample):
    o, d, hit, t, lo, hi = (sample[k] for k in ("origin", "direction", "hit", "t", "t_min", "t_max"))
    u, v = sample["barycentrics"]
    error = sample["max_axis_error_m"]
    require(all(map(xyz, (o, d, hit))) and any(d) and all(map(finite, (t, lo, hi, u, v, error)))
            and 0 <= lo <= t <= hi and min(u, v) >= -1e-5 and u+v <= 1.00001,
            "invalid ray or barycentrics")
    a, b, c = sample["triangle"]
    ab = [x-y for x, y in zip(b, a)]
    ac = [x-y for x, y in zip(c, a)]
    require(any(ab[i]*ac[i-1] != ac[i]*ab[i-1] for i in range(3)), "degenerate ray triangle")
    # Inputs were captured in f32. Include the producer's rounding allowance
    # when independently reconstructing both positions in double precision.
    scale = max(abs(x) for x in [*o, *hit, *(t*x for x in d)])
    tolerance = 1e-4 + 8 * 2**-23 * scale
    ray = [x + t*y for x, y in zip(o, d)]
    point = [x + u*y + v*z for x, y, z in zip(a, ab, ac)]
    require(math.isfinite(tolerance) and 0 <= error <= tolerance and all(
        math.isfinite(x) and math.isfinite(y) and max(abs(x-z), abs(y-z), abs(x-y)) <= tolerance
        for x, y, z in zip(ray, point, hit)), "hardware ray and projected triangle disagree")


def read(folder, name, side, sources, gaps):
    doc = json.loads((folder / (name + ".json")).read_bytes())
    samples, previous = {}, None
    for row in doc["frames"]:
        evidence = row.get("lumen_evidence")
        if evidence is None:
            gaps.add(f"{side} {name} lacks a saved Lumen observation")
            continue
        tick = row["sim_frame"]
        require(evidence["regional"] is False and count(evidence["shot_frame"])
                and evidence["shot_frame"] == tick, "wrong projected ray draw or view")
        receipt = lumen_receipts.clip_cards(row)
        rays = evidence.get("projected_height")
        if receipt["state"] != "recorded":
            require(rays is None, "ray evidence on a fallback draw")
            gaps.add(f"{side} {name} {receipt['state']}")
            continue
        require(all(receipt["submissions"][k] == "submitted" for k in ("screen_probes", "surface_cache")),
                "missing current probe or surface submission")
        require(previous is None or previous < receipt["gi_trace"], "repeated or reversed GI trace")
        previous = receipt["gi_trace"]
        if rays is None:
            gaps.add(f"{side} {name} lacks projected ray evidence")
            continue
        n, sample = rays["hits"], rays["sample"]
        require(count(n) and n < 2**32 and (sample is None) == (n == 0), "stale projected sample")
        if n:
            require(rays["reason"] is None, "ray sample on a failed query")
            pair = owner(sample, sources, side)
            verify_intersection(sample)
            samples[row["frame"]] = dict(object=pair[side]["object"], tick=tick, hits=n, sample=sample,
                                         source_sha256=pair[side]["source_sha256"],
                                         source_material_sha256=pair[side]["source_material_sha256"],
                                         source_name=pair[side]["source_name"])
    return samples


def compare(on, off):
    camera = displacement_pair.compare(on, off)
    gaps = set(camera["gaps"])
    results, paired = {}, 0
    for folder in (on, off):
        meta = json.loads((folder / "inputs.json").read_bytes())
        require(meta.get("lumen_clip_evidence") is True and all(flag(meta["args"], key) is True for key in
                ("gi-contact", "devlogs", "scene-light-capture", "rt-gi", "lumen-screen-probes",
                 "lumen-surface-cache")), "missing projected ray controls")
    if camera["sources"]:
        for name, clip in camera["clips"].items():
            active = read(on, name, "active", camera["sources"], gaps)
            control = read(off, name, "control", camera["sources"], gaps)
            covered = {(row["frame"], row["object"]) for row in clip["covered"]}
            identity = ("tick", "source_name", "source_sha256", "source_material_sha256")
            matched = [i for i in active if i in control and (i, active[i]["object"]) in covered
                       and all(active[i][k] == control[i][k] for k in identity)]
            paired += len(matched)
            result = dict(frames=clip["frames"], active_sampled_frames=len(active),
                          control_sampled_frames=len(control), paired_frames=matched)
            if matched:
                i = matched[0]
                result["first_pair"] = dict(frame=i, active=active[i], control=control[i])
            results[name] = result
    if not paired:
        gaps.add("no same-frame projected source with two static ray hits and active camera samples")
    return dict(state="incomplete" if gaps else "observed", gaps=sorted(gaps), clips=results,
                commit=camera["commit"], exe_sha256=camera["exe_sha256"], paired_frames=paired,
                scope="Same source mesh, camera and draw tick. Queries can select different points or "
                      "triangles. No claim of matching ray directions, final pixels or shadow hits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.active, args.control)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(state="invalid", error=str(exc))))
        return 2
    return int(result["state"] != "observed")


if __name__ == "__main__":
    raise SystemExit(main())

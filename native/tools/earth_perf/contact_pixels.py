"""Read matched native clip display pixels selected by the current GI corner evidence.

The renderer already emits the pre-filter correction at its full-resolution
pixel. A saved PNG has every final pixel, including ones the fixed light
probes miss. The disabled control has no correction selector of its own.
"""
from collections import Counter
from io import BytesIO
import json
import math
from statistics import fmean

from . import sun_reuse
from .light_receipts import address, count, digest, finite, flag, require
from .radiosity_receipts import luma


def corner_grid(data):
    """Select repeat observations first, with ties in capture order. Only locations carry over."""
    from .lumen_receipts import corner_contact
    hits = Counter()
    size = None
    try:
        report = json.loads(data)
        require(report["mode"] == "clip", "Expected a prior Lumen clip report")
        for frame in report["observations"]:
            task = frame["tasks"]["P-L15"]
            c = task["counters"]
            if task["state"] != "measured" or not corner_contact(c):
                continue
            dims = frame["view"]["size"]
            require(len(dims) == 2 and all(count(d) and 0 < d <= 65536 for d in dims)
                    and (size is None or dims == size), "Inconsistent contact source extent")
            size = dims
            point = tuple(c["corners"]["sample"]["pixel"])
            require(trace_pixel(point, size), "Invalid contact source pixel")
            hits[point] += 1
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Incomplete contact source report") from exc
    require(hits, "No corrected GI corners in source clip")
    return size, [[x / size[0], y / size[1]] for (x, y), _ in hits.most_common(32)]


def trace_pixel(point, size):
    return all(p % 2 == 0 and p // 2 < max(1, lim // 2) for p, lim in zip(point, size))


def inputs(on, off):
    """Freeze the entire request, including settings, before joining either side."""
    def plan(root, enabled):
        specs, vsm, (build, args, settings) = sun_reuse.clip_plan(root)
        switches = ("--gi-contact", "--no-gi-contact")
        require(sum(args.count(x) for x in switches) == 1 and flag(args, "gi-contact") is enabled,
                "Expected one explicit GI contact control")
        require(not any(spec.get("hud") for spec in specs), "HUD overlay can replace the sampled pixels")
        grid = json.loads((root / "inputs.json").read_bytes()).get("clip_light_grid", {})
        return specs, vsm, build, [x for x in args if x not in switches], settings, grid

    current = plan(on, True)
    require(current == plan(off, False), "Another input changed with GI contact")
    return current[-1].get("contact_source")


def attach(out, row, requested, sha):
    """Retain the checked image identity and distinguish missing instrumentation from off."""
    status = row["lumen"].get("gi_contact")
    samples = row["light_samples"]
    route = samples.get("gi_route") or {}
    stamp = route.get("contact")
    decision = out["tasks"]["P-L15"]["counters"]
    proof = out["contact_display"] = dict(sha256=sha, status=status, stamp=stamp, gap=None)
    if status is None:
        proof["gap"] = "missing_contact_status"
        return
    active = status["active"]
    submitted = status["submitted_frames"]
    require(status["requested"] is requested and type(active) is bool
            and (submitted is None or count(submitted))
            and (active or decision is None), "Disabled or mismatched GI contact counters")
    if active:
        require(requested and status["compiled"] is True and status["reason"] is None
                and submitted, "Invalid GI contact ownership")
    elif requested:
        require(isinstance(status["reason"], str) and status["reason"].strip(),
                "Missing contact fallback reason")
        proof["gap"] = status["reason"]
        return
    else:
        require(status["compiled"] is False and status["reason"] == "not requested"
                and not submitted, "Invalid disabled GI contact control")
    if out["state"] != "recorded":
        proof["gap"] = out["state"]
        return
    if route.get("status") != "recorded" or stamp is None:
        proof["gap"] = "missing_contact_stamp" if route.get("status") == "recorded" else "unaligned_or_missing_gi"
        return
    probes = out["probes"]
    require(set(stamp) == {"scene_frame", "gi_trace", "gi_frame", "submitted_frames", "active",
                           "room_shade_made", "light_field"}, "Unsupported GI contact stamp")
    require(all(count(stamp[k]) for k in ("scene_frame", "gi_trace", "gi_frame", "submitted_frames"))
            and stamp["scene_frame"] == out["scene_frame"] > 0
            and stamp["gi_trace"] == out["gi_trace"] > 0
            and stamp["gi_frame"] == probes["gi_frame"] >= stamp["gi_trace"]
            and stamp["submitted_frames"] == submitted <= stamp["gi_trace"]
            and stamp["active"] is active and type(stamp["room_shade_made"]) is bool
            and type(stamp["light_field"]) is bool and count(route["frame"]),
            "Stale GI trace, frame or contact decision")
    proof["history_frame"] = route["frame"]
    if stamp["room_shade_made"]:
        proof["gap"] = "separate_room_factor"
    elif not stamp["light_field"]:
        proof["gap"] = "missing_light_field"
    elif (out["owner"] != "screen probes" or probes["filter"]["active"] is not True
          or out["submissions"]["screen_probes"] != "submitted"):
        proof["gap"] = "missing_filtered_gather"
    elif active and decision is None:
        proof["gap"] = "missing_receiver_decisions"
    size = out["view"]["size"]
    layers = samples["layers"]
    half = [max(1, d//2) for d in size]
    if (route["active"] != size or any(layers.get(k, {}).get("size") != size
                                       for k in ("raster", "normal", "composite", "display"))
            or any(layers.get(k, {}).get("size") != half for k in ("gi_depth", "gi_irradiance"))):
        proof["gap"] = "unaligned_output"
    if proof["gap"] is None:
        proof["format"] = layers["display"]["format"]
        taps = layers["display"]["patches"]
        require(len(taps) == len(samples["uv"]) > 0, "Missing display taps")
        proof["display_checks"] = []
        for i, tap in enumerate(taps):
            point = tap["pixel"]
            require(point == layers["normal"]["patches"][i]["pixel"]
                    and len(point) == 2 and all(count(p) and p < limit for p, limit in zip(point, size))
                    and len(tap["rgba"]) == 4, "Misaligned display tap")
            proof["display_checks"].append((point, display_codes(tap["rgba"][:3], proof["format"])))


def bind_taps(out, samples, source):
    """Bind the gather and the actual traced additions to the same draw and grid."""
    size = out["view"]["size"]
    require(size == source["size"], "Contact clip extent differs from the pinned grid")
    saved = samples.get("contact_composite")
    if saved is None:
        out["contact_display"]["gap"] = "missing_contact_composite"
        return
    require(count(saved["scene_frame"]) and saved["scene_frame"] == out["scene_frame"],
            "Stale contact composite")
    if saved["state"] == "unavailable":
        require(isinstance(saved["reason"], str) and saved["reason"].strip(), "Missing composite reason")
        out["contact_display"]["gap"] = saved["reason"]
        return
    require(saved["state"] == "recorded" and saved["size"] == size
            and len(saved["taps"]) == len(out["taps"]), "Wrong contact composite extent")
    for i, tap in enumerate(out["taps"]):
        patch = samples["gi_route"]["patches"][i]
        require(tap["pixel"] == address(samples["uv"][i], size) == patch["trace_pixel"]
                and trace_pixel(tap["pixel"], size), "Contact tap misses its trace pixel")
        actual = saved["taps"][i]
        require(actual["pixel"] == tap["pixel"] and all(map(count, actual["pixel"]))
                and count(actual["adds"]), "Wrong contact composite receiver")
        if actual["adds"]:
            require(set(actual) == {"pixel", "adds", "ao", "fade", "support"}
                    and all(finite(actual[k]) for k in ("ao", "fade", "support"))
                    and actual["fade"] > 0 and actual["support"] > 0, "Invalid traced addition")
        else:
            require(set(actual) == {"pixel", "adds"}, "Stale traced addition")
        tap["traced_add"] = actual
        if tap.get("probe_owned"):
            tap["donor_key"] = patch["donor_key"]


def receiver(a, b, sample):
    pixel = sample["pixel"]
    for x, y in zip(a["taps"], b["taps"]):
        if x["pixel"] != pixel or y["pixel"] != pixel:
            continue
        if not (x.get("probe_owned") and y.get("probe_owned")):
            return dict(gap="missing_gather_support")
        if any(x[k] != y[k] for k in ("normal", "depth", "roughness", "donor_key")):
            return dict(gap="different_receiver_or_stencil")
        normal = [2*v-1 for v in x["normal"][:3]]
        length = math.hypot(*normal)
        # The gather normalizes the G-buffer before packing the corner into snorm8.
        require(length > 0 and x["normal"][3] >= .25 and all(
            abs(v/length - n) <= .5/127 + 1e-6 for v, n in zip(normal, sample["normal"])),
            "Corner disagrees with its tapped normal")
        on, off = x["traced_add"], y["traced_add"]
        gap = None
        if any(tap["adds"] > 1 for tap in (on, off)):
            gap = "repeated_traced_add"
        elif not (on["adds"] and off["adds"]):
            gap = "missing_traced_add"
        elif on["ao"] != 1 or off["ao"] != 1:
            gap = "non_neutral_traced_ao"
        return dict(gap=None, depth=x["depth"], donor_key=x["donor_key"], roughness=x["roughness"],
                    filtered_luma_on=x["gi"], filtered_luma_off=y["gi"],
                    composite=dict(gap=gap, enabled=on, disabled=off))
    return dict(gap="outside_pinned_grid")


def display_codes(rgb, fmt):
    """Invert display tap linearization, including the native HDR preview shoulder."""
    require(len(rgb) == 3 and all(type(c) in (float, int) and math.isfinite(c) for c in rgb),
            "Invalid display tap")
    if fmt == "Rgba16Float":
        # display::preview maps the HDR color to an SDR PNG, reducing chroma
        # only when the brightest channel would exceed the PNG gamut.
        y = luma(rgb)
        excess = max(0., y-.75)
        mapped = min(y, .75) + excess / (1 + 4*excess)
        gain = mapped/y if y > .75 else 1.
        top = max(rgb)
        chroma = (1-mapped)/(top-y) if top*gain > 1 else gain
        rgb = [mapped+(c-y)*chroma for c in rgb]
    else:
        require(fmt in ("Rgba8Unorm", "Rgba8UnormSrgb", "Bgra8Unorm", "Bgra8UnormSrgb")
                and all(0 <= c <= 1 for c in rgb), "Unsupported native display tap")
    return [255*min(1., max(0., 12.92*c if c <= .0031308 else 1.055*c**(1/2.4)-.055)) for c in rgb]


def display(root, entry, pixel):
    """Use native RGBA8 output codes, independent of the source texture's HDR format."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Contact display pixels require Pillow to read the native PNGs") from exc

    x, y = pixel
    w, h = entry["view"]["size"]
    data = (root / entry["view"]["file"]).read_bytes()
    sha = digest(data)
    require(sha == entry["contact_display"]["sha256"] and data[24:26] == b"\x08\x06",
            "Changed clip PNG or wrong native pixel format")
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        require(image.size == (w, h) and image.mode == "RGBA", "Unmatched display extent")
        for point, codes in entry["contact_display"]["display_checks"]:
            rgb = image.getpixel(tuple(point))[:3]
            # Half a PNG code is the quantization interval. Account for f32 rounding.
            require(all(abs(a-b) <= .5001 for a, b in zip(rgb, codes)),
                    "Native display taps disagree with the saved PNG")
        rgb = image.getpixel((x, y))[:3]
        neighbors = [luma(image.getpixel((i, j))[:3]) for j in range(max(y-1, 0), min(y+2, h))
                     for i in range(max(x-1, 0), min(x+2, w)) if (i, j) != (x, y)]
    return dict(sha256=sha, rgb8=rgb, luma8=luma(rgb), neighbors=len(neighbors),
                local_contrast8=fmean(neighbors)-luma(rgb) if neighbors else None)


def compare(on, off, series, reference, source=None):
    """Use the enabled draw's exact packed location on both sides, in either CLI order."""
    gaps, rows = Counter(), []
    no_corner = 0
    require(len(series) == len(reference) > 0, "Missing paired GI contact frames")
    previous = None
    for a, b in zip(series, reference):
        require(a["view"] == b["view"] and a["frame"] == b["frame"] and a["uv"] == b["uv"]
                and a["scene_frame"] == b["scene_frame"], "Unmatched GI contact views or clocks")
        aa, bb = a["contact_display"], b["contact_display"]
        if aa["gap"] or bb["gap"]:
            gaps.update(set(filter(None, (aa["gap"], bb["gap"]))))
            continue
        require(a["gi_trace"] == b["gi_trace"] and aa["stamp"]["gi_frame"] == bb["stamp"]["gi_frame"]
                and aa["history_frame"] == bb["history_frame"] and aa["format"] == bb["format"],
                "Unmatched contact histories, trace clocks or display formats")
        submitted = aa["stamp"]["submitted_frames"]
        if previous is not None:
            then, prior = previous
            require(0 < submitted-prior <= a["gi_trace"]-then, "Stale contact submission clock")
        previous = a["gi_trace"], submitted
        corners = a["tasks"]["P-L15"]["counters"].get("corners")
        if corners is None:
            gaps["missing_corner_selection"] += 1
            continue
        sample = corners["sample"]
        if sample is None:
            no_corner += 1
            continue
        require(a["tasks"]["P-L15"]["state"] == "measured", "Unmeasured GI correction")
        pixel = sample["pixel"]
        require(set(sample) == {"pixel", "normal", "bent_normal", "blocker_normals", "residual",
                                "relative_luma_loss", "before_luma", "after_luma"},
                "Unsupported GI corner evidence")
        require(trace_pixel(pixel, a["view"]["size"]),
                "GI correction outside the traced half-rate footprint")
        enabled, disabled = display(on, a, pixel), display(off, b, pixel)
        difference = enabled["luma8"] - disabled["luma8"]
        u, v = enabled["local_contrast8"], disabled["local_contrast8"]
        n, bent = sample["normal"], sample["bent_normal"]
        cosine = sum(x*y for x, y in zip(n, bent)) / (math.hypot(*n)*math.hypot(*bent))
        rows.append(dict(sim_frame=a["frame"], scene_frame=a["scene_frame"], gi_trace=a["gi_trace"],
                         file=a["view"]["file"], pixel=pixel, correction=sample,
                         bend_deg=math.degrees(math.acos(max(-1., min(1., cosine)))),
                         enabled=enabled, disabled=disabled, delta_luma8=difference,
                         delta_local_contrast8=u-v if u is not None and v is not None else None))
        if source:
            rows[-1]["gather_receiver"] = receiver(a, b, sample)
    if not rows:
        gaps["no_matched_corner"] += 1
    matched = accepted = None
    ownership = "unmeasured"
    if source:
        composites = [r["gather_receiver"]["composite"] for r in rows if r["gather_receiver"]["gap"] is None]
        matched = len(composites)
        accepted = sum(c["gap"] is None for c in composites)
        gaps.update(c["gap"] for c in composites if c["gap"])
        if not matched:
            gaps["no_matching_receiver_tap"] += 1
        ownership = "observed" if accepted and not gaps else "partial"
    return dict(state="partial" if gaps else "observed", gaps=dict(gaps), frames=len(series),
                measured_frames=sum(a["tasks"]["P-L15"]["state"] == "measured" for a in series),
                contact_source=source, matched_receiver_taps=matched, matched_composite_taps=accepted,
                composite_ownership=ownership,
                no_selected_corner=no_corner, sampled=len(rows),
                darker=sum(r["delta_luma8"] < 0 for r in rows),
                lighter=sum(r["delta_luma8"] > 0 for r in rows),
                unchanged=sum(r["delta_luma8"] == 0 for r in rows), samples=rows,
                scope="Sampled two-wall corrections precede filtering. Display differences are enabled minus "
                      "disabled at its full-resolution coordinate. Local contrast is adjacent mean minus "
                      "center in PNG luma codes. Matched composite taps have one recorded traced "
                      "diffuse addition with AO equal to one on each side. This measurement covers "
                      "the additive branch before blending. Final display pixels can mix other light.")

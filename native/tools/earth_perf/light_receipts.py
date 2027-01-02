"""Read completed native --light-check / --light-reference reports.

From native run python3 -m tools.earth_perf.light_receipts REPORT [--against REPORT].
Fixed-light reports require a frozen camera plan and at least two named poses.
A pair changes only --restir-di, --virtual-shadow-maps or --gi-contact.
The last requires --devlogs and recorded GI contact corrections.
A direct pair reports the sampled DI addition and separately checks the sum
of retained raster and DI against the clustered reference. Missing or unequal
combined samples keep that pair partial.
Use --atlas-check to inspect native editor images and optionally compare a
matching local-shadows-off editor capture via --against.
Use --clip-check for native keyed --play-look --clip reports and --against
for the same camera sequence with virtual shadow maps explicitly disabled.
Use --di-clip-check to compare fresh-pick shadow history against the corresponding
history-off clip at the same shadow-map setting.
Use --lamp-series to check a native editor lamp sequence. Add --against
HISTORY_OFF_REPORT to pair two runs with the same staged actor and lamp edits.
The command reads the original reports without modifying them and emits JSON.
"""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import NamedTuple

# proof.light_plan fixes this layout from models.rs on the release path.
UV = [[0.5, 0.5], [0.5, 0.75], [0.25, 0.75], [0.75, 0.75]]
FRAMES = 72
LW = (0.2126, 0.7152, 0.0722)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def count(n):
    return type(n) is int and n >= 0


def finite(n):
    return type(n) in (float, int) and math.isfinite(n)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def flag(args, key):
    for arg in reversed(args):
        if arg in ("--" + key, "--no-" + key):
            return arg == "--" + key
    return None


def address(uv, size):
    # light_samples.rs rounds positive halves up. PFM rows run in reverse.
    return [min(n - 1, math.floor(v * n + 0.5)) for v, n in zip(uv, size)]


def linear(path, scene):
    """Verify the native PFM against the recorded scene-light percentiles."""
    with path.open("rb") as f:
        require(f.readline(16) == b"PF\n", "expected native RGB PFM")
        w, h = map(int, f.readline(64).split())
        require(w > 0 and h > 0 and f.readline(16) == b"-1.0\n", "bad PFM size or scale")
        require(scene["source"].split()[0] == f"{w}x{h}", "scene target size")
        require(path.stat().st_size == f.tell() + 12*w*h, "PFM payload size")
        rgb = array("f")
        rgb.fromfile(f, 3*w*h)
    if sys.byteorder == "big":
        rgb.byteswap()
    pixels = iter(rgb)
    y = [r*LW[0] + g*LW[1] + b*LW[2] for r, g, b in zip(pixels, pixels, pixels)]
    require(all(map(math.isfinite, y)), "nonfinite linear radiance")
    stats = scene["luminance_cd_m2"]
    require(stats["n"] == w*h and finite(scene["cd_per_unit"]) and scene["cd_per_unit"] > 0,
            "incomplete scene-light statistics")
    ordered = sorted(y)
    for q in (1, 10, 50, 90, 99):
        key = f"p{q:02d}"
        # scene_light.rs measures before scaling the three f32 channels separately.
        expected = ordered[math.floor((len(y)-1) * (q/100) + 0.5)]
        require(finite(stats[key]) and math.isclose(stats[key], expected, rel_tol=5e-6, abs_tol=1e-6),
                f"PFM and scene-light disagree at {key}")
    values = [y[(h-1-py)*w + px] for px, py in (address(uv, [w, h]) for uv in UV)]
    return [w, h], y, dict(percentiles_cd_m2=stats, probes_cd_m2=values)


PAGE_COUNTS = ("plans", "requested", "mapped", "unmapped", "allocations", "invalidated", "evicted",
               "static_redraws", "static_reuse", "posed_redraws", "receipts")
SAMPLE_COUNTS = ("candidates", "mapped", "misses", "overflow", "clipmap_address_reads", "clipmap_repeated_reads")


def pages(vsm, direct, requested):
    require(direct["active"] is vsm["active"] and direct["fallback_reason"] == vsm["fallback_reason"]
            and direct["mapped"] == vsm.get("mapped"), "VSM state disagrees with lighting submission")
    return page_window(vsm, requested, "shot")


def page_window(vsm, requested, field):
    active, allocated, fallback = vsm["active"], vsm["allocated"], vsm["fallback_reason"]
    require(type(active) is bool and type(allocated) is bool, "invalid VSM state")
    require((not active or allocated) and (active or isinstance(fallback, str) and fallback),
            "VSM missing allocation or fallback")
    require(not (requested is False and allocated), "VSM allocated despite explicit disable")
    result = dict(requested=requested, active=active, allocated=allocated, fallback=fallback,
                  mapped_last=vsm.get("mapped"), layout=vsm.get("layout"))
    window = vsm[field]
    if not allocated:
        require(window is None and vsm.get("mapped") is None, "unallocated VSM has page evidence")
        return result
    require(isinstance(window, dict), f"missing VSM {field} deltas")
    totals = vsm["totals"]
    for key in PAGE_COUNTS:
        require(count(window[key]) and count(totals[key]) and window[key] <= totals[key],
                f"invalid VSM window {key}")
    for row in (window, totals):
        require(row["requested"] == row["mapped"] + row["unmapped"]
                and row["mapped"] == row["static_redraws"] + row["static_reuse"] == row["posed_redraws"],
                "inconsistent VSM page accounting")
        depth = row["depth_samples"]
        require(all(count(depth[k]) for k in ("stride", "candidates", "mapped", "misses", "overflow"))
                and depth["stride"] > 0 and depth["mapped"] + depth["misses"] == depth["candidates"]
                and depth["overflow"] <= depth["candidates"], "invalid VSM depth samples")
    sample = window["depth_samples"]
    require(sample["stride"] == totals["depth_samples"]["stride"] and all(
        sample[k] <= totals["depth_samples"][k] for k in ("mapped", "misses", "overflow")),
        "VSM sample window exceeds cumulative feedback")
    require(count(window["held_before"]) and count(window["held_after"])
            and count(totals["held"]) and window["held_after"] == totals["held"],
            "VSM residency window")
    if active:
        require(count(vsm["mapped"]) and count(vsm["requested"]) and 0 < vsm["mapped"] <= vsm["requested"]
                and window["plans"] and vsm["mapped"] <= window["mapped"],
                "no mapped pages for active VSM")
    else:
        require(not vsm.get("mapped"), "inactive VSM reports mapped pages")
    result.update(window={k: window[k] for k in PAGE_COUNTS}, returned_depth_samples=sample)
    return result


def probes(samples, masks, size, frame, active):
    require(samples["uv"] == UV and masks["count"] == len(UV), "wrong renderer probes")
    require(samples["frame"] == masks["frame"] == frame, "light probe frame")
    layers = samples["layers"]
    require("resolved" in layers, "missing resolved probes")
    if active:
        require("restir_diffuse" in layers,
                f"active DI missing restir_diffuse at frame {frame}. Saved inputs cannot verify output.")
        require("normal" in layers and "diffuse_factor" in layers, "missing DI receiver layers")
    else:
        require("restir_diffuse" not in layers, f"stale restir_diffuse on inactive DI frame {frame}")
    for name in ("resolved", "normal", "diffuse_factor", "restir_diffuse"):
        if name not in layers:
            continue
        layer = layers[name]
        dims = [max(1, n//2) for n in size] if name == "restir_diffuse" else size
        side = layer["side"]
        require(layer["size"] == dims and len(layer["patches"]) == len(UV)
                and count(side) and 0 < side <= min(dims), f"{name} dimensions")
        for uv, patch in zip(UV, layer["patches"]):
            pixel = address(uv, dims)
            origin = [min(max(p-side//2, 0), n-side) for p, n in zip(pixel, dims)]
            require(patch["pixel"] == pixel and patch["origin"] == origin and len(patch["rgba"]) == 4
                    and all(map(finite, patch["rgba"])), f"invalid {name} probe")

    def mask(name, test):
        if name not in layers:
            return None
        return sum(1 << i for i, p in enumerate(layers[name]["patches"]) if test(p["rgba"]))

    def positive(v):
        return max(v[:3]) > 0

    opaque = mask("normal", lambda v: 0.25 <= v[3] < 0.85)
    response = mask("diffuse_factor", positive)
    expected = dict(opaque=opaque, glass=mask("normal", lambda v: v[3] >= 0.85),
                    no_primary=mask("normal", lambda v: v[3] < 0.25),
                    opaque_with_response=None if None in (opaque, response) else opaque & response,
                    nonzero_di_texel=mask("restir_diffuse", positive))
    for k, bits in expected.items():
        require(masks[k] == bits and (bits is None or count(masks[k])), f"wrong receiver mask {k}")
    return expected


def census(row):
    n, kept = row["attempted"], row["kept"]
    require(count(n) and kept == min(n, 1024) and row["capacity"] == 1024
            and row["overflow"] == n - kept, "light prefix or overflow")
    words = row["eligible_words"]
    require(len(words) == (kept+31)//32 and all(count(v) and v < 1 << min(32, kept-32*i)
            for i, v in enumerate(words)), "eligible mask outside captured light prefix")
    require(count(row["eligible"]) and all(map(count, row["eligible_by_kind"].values()))
            and row["eligible"] == sum(row["eligible_by_kind"].values()) == sum(bin(v).count("1") for v in words),
            "eligible light counts")
    fields = {k: row[k] for k in ("attempted", "kept", "overflow", "eligible", "eligible_by_kind")}
    if "eligible_payload_sha256" in row:
        sha = row["eligible_payload_sha256"]
        require(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
                "invalid light payload digest")
        fields["eligible_payload_sha256"] = sha
    return fields


def mover_encoding(record, history):
    # Before signed shares, history captures had no marker and added two
    # to a mover's share. Never infer the format from individual pixels.
    if "mover_encoding" not in record:
        return "offset" if history else None
    require(history and record["mover_encoding"] == "signed", "invalid DI mover encoding")
    return "signed"


def mover_share(alpha, encoding):
    if encoding == "signed":
        require(-1 <= alpha <= 1 or alpha == 2, "invalid signed DI share")
        return alpha < 0 or alpha == 2, 0 if alpha == 2 else abs(alpha)
    require(encoding == "offset" and (0 <= alpha <= 1 or 2 <= alpha <= 3), "invalid legacy DI share")
    return alpha >= 2, alpha - 2 if alpha >= 2 else alpha


def source_probes(di, data, base, frame, points):
    """Join centre-ray probes to the last raw light prefix, before rank remapping."""
    if "source_probes" not in di:
        return dict(state="unavailable", reason="not_recorded")
    probes = di["source_probes"]
    n = di["final_list"]["kept"]
    history = di["shadow_history"]
    encoding = "unshadowed_rgb_and_encoded_share" if history else "shaded_rgb"
    require(probes["state"] == "measured" and probes["scene_frame"] == frame
            and probes["roster_slots"] == n and type(history) is bool
            and probes["prefilter"] == encoding and len(probes["samples"]) == len(points),
            "stale DI source probes")
    movers = mover_encoding(probes, history)
    samples = []
    for xy, tap in zip(points, probes["samples"]):
        require("mover_encoding" not in tap, "DI mover encoding belongs to the source record")
        slots, full = tap["evaluated_slots"], [2*x for x in xy]
        raw, filtered = tap["prefilter_rgba"], tap["filtered_rgba"]
        require(tap["half_xy"] == xy and tap["full_xy"] == full and count(slots) and slots <= n
                and len(raw) == len(filtered) == 4 and all(map(finite, raw + filtered)),
                "wrong source probe address or range")
        if history:
            _, decoded = mover_share(raw[3], movers)
        if tap["state"] == "no_primary_receiver":
            require(not set(tap).intersection(("sources", "unshadowed_rgb", "centre_visible_rgb", "current_share")),
                    "DI sources without receiver")
            samples.append(tap)
            continue
        require(tap["state"] == "measured" and xyz(tap["world"]) and xyz(tap["normal"]),
                "missing DI source receiver")
        if history:
            share = tap["current_share"]
            # Signed shares are copied directly from the same half-float.
            # Even the smallest positive share must survive this check.
            require(finite(share) and 0 <= share <= 1
                    and math.isclose(share, decoded, abs_tol=0. if movers == "signed" else 1e-6),
                    "invalid DI current share")
        else:
            require("current_share" not in tap, "DI share without history")
        seen = set()
        visible = 0
        free, traced = [0.] * 3, [0.] * 3
        for lamp in tap["sources"]:
            slot = lamp["raw_slot"]
            require(count(slot) and slot < slots and slot not in seen
                    and di["final_list"]["eligible_words"][slot//32] & (1 << (slot%32)),
                    "duplicate or unsupported DI slot")
            seen.add(slot)
            # GpuLight[64], independent of the optional rank table after the prefix.
            offset = base + 64 * slot
            rgb, pos, kind = lamp["unshadowed_rgb"], lamp["position"], lamp["kind"]
            require(xyz(pos) and all(abs(v) <= 3.4028234663852886e38 for v in pos)
                    and struct.pack("<3f", *pos) == data[offset:offset + 12]
                    and count(kind) and kind == struct.unpack_from("<I", data, offset + 52)[0]
                    and type(lamp["centre_visible"]) is bool and xyz(rgb) and min(rgb) >= 0 and max(rgb) > 0,
                    "invalid raw DI source")
            visible += lamp["centre_visible"]
            for j in range(3):
                free[j] += rgb[j]
                if lamp["centre_visible"]:
                    traced[j] += rgb[j]
        for name, values in (("unshadowed_rgb", free), ("centre_visible_rgb", traced)):
            require(xyz(tap[name]) and all(math.isclose(x, y, rel_tol=1e-6)
                    for x, y in zip(tap[name], values)), "DI source sum mismatch")
        samples.append(dict(tap, supported=len(seen), centre_visible=visible, occluded=len(seen)-visible))
    return dict(probes, samples=samples)


SURFACE = ("depth", "normal_rgb10", "response")
RECEIVER_BITS = {"opaque": 1, "props": 2, "vehicles": 4, "people": 8}


def surface(tap):
    if not any(k in tap for k in SURFACE):
        return None
    require(all(k in tap for k in SURFACE), "incomplete saved receiver surface")
    depth, normal, response = (tap[k] for k in SURFACE)
    require(finite(depth) and 0 <= depth <= 1 and count(normal) and normal < 1 << 30
            and len(response) == 4 and all(map(finite, response)), "invalid saved receiver surface")
    return depth, normal, response


def checked_geometry(tap, samples, index, *, glass=False):
    """Confirm the material tag independently wherever the full-resolution probe coincides."""
    depth, normal = tap.get("depth"), tap.get("normal_rgb10")
    require(finite(depth) and 0 <= depth <= 1 and count(normal) and normal < 1 << 30,
            "invalid stamped receiver geometry")
    if samples is None:
        return
    layers = samples["layers"]
    require("normal" in layers, "missing stamped normal")
    patch = layers["normal"]["patches"][index]
    if patch["pixel"] != tap["full_xy"]:
        return
    n = patch["rgba"]
    packed = sum(round(x*1023) << (10*k) for k, x in enumerate(n[:3]))
    tag = "glass" if n[3] >= .85 else "opaque" if n[3] >= .5 else "people" if n[3] >= .25 else None
    expected = "glass" if glass else "people" if tap["class"] == "people" else "opaque"
    require(tag == expected and packed == normal, "wrong packed receiver tag or normal")
    if not glass:
        require(layers["diffuse_factor"]["patches"][index]["rgba"] == tap["response"],
                "receiver and saved response disagree")


def people_supported(command, reference):
    # The opt-in alone never proves an eligible submitted list or an actual winner.
    return (flag(command, "rt-people-receivers") is True
            and flag(command, "physical-materials") is not False
            and not any(flag(command, k) for k in ("pt-specular", "path-trace", "pt-restir-di"))
            and (not reference or all(flag(command, k) is not False for k in ("rt-gi", "rt-reflect"))))


def clustered_receivers(samples, routes, size, frame, command=(), di=None):
    role = "retained" if routes["active"] else "reference"
    if routes["active"]:
        require("clustered_receivers" not in samples, "stale clustered reference on active DI")
        record = (di or {}).get("clustered_receivers")
    else:
        record = samples.get("clustered_receivers")
    if record is None:
        return dict(state="unavailable", reason="not_recorded")
    require(record.get("role", "reference") == role and record["scene_frame"] == frame,
            "stale clustered reference or retained pass")
    if record["state"] == "unavailable":
        require(record.get("reason") and "samples" not in record, "unavailable reference carries samples")
        return record
    require(record["state"] == "recorded" and record["size"] == size and record["capacity"] == 16
            and len(record["samples"]) == len(UV), "wrong clustered receipt extent")
    for i, (tap, uv) in enumerate(zip(record["samples"], UV)):
        pixel = address(uv, size)
        full = [2*min(p//2, max(0, d//2-1)) for p, d in zip(pixel, size)]
        state, candidates = tap["state"], tap["candidates"]
        require(tap["full_xy"] == full and all(map(count, tap["full_xy"])) and count(candidates),
                "wrong clustered cell or candidate count")
        if state == "glass_excluded" and ("depth" in tap or "normal_rgb10" in tap):
            require(set(tap) == {"state", "full_xy", "candidates", "depth", "normal_rgb10"},
                    "glass exclusion carries a clustered contribution")
            checked_geometry(tap, samples, i, glass=True)
            continue
        if state in ("no_composite_sample", "unsupported_people", "glass_excluded", "candidate_overflow",
                     "no_matching_fragment", "ambiguous_fragment"):
            require(not (set(tap) - {"state", "full_xy", "candidates"})
                    and (state != "candidate_overflow" or candidates > record["capacity"])
                    and (state != "ambiguous_fragment" or 2 <= candidates <= record["capacity"]),
                    "unmatched receiver carries a contribution")
            continue
        identity = surface(tap)
        require(identity is not None and 0 < candidates <= record["capacity"]
                and tap["class"] in ("opaque", "props", "vehicles", "people")
                and (tap["class"] != "people" or people_supported(command, not routes["active"]))
                and (routes[tap["class"]]["owner"] == "raster"
                     or routes["active"] and routes[tap["class"]]["owner"] == "megalights"),
                "clustered diffuse owner or surface mismatch")
        checked_geometry(tap, samples, i)
        terms, gain, rgb, applied = (tap[k] for k in ("terms", "gain", "diffuse_rgb", "contribution_rgb"))
        require(count(terms) and finite(gain) and gain >= 0 and xyz(rgb) and xyz(applied)
                and min(rgb+applied) >= 0 and (terms or not any(rgb))
                and all(math.isclose(gain*x, y, rel_tol=1e-5, abs_tol=1e-8) for x, y in zip(rgb, applied))
                and state == ("no_supported_term" if not terms else "accepted_lit" if any(applied) else "accepted_dark"),
                "clustered diffuse contribution mismatch")
    return record


def compare_receivers(active, reference):
    direct, clustered = active["receiver_contributions"], reference["clustered_receivers"]
    if direct["state"] != "measured" or "samples" not in direct or clustered["state"] != "recorded":
        return dict(state="unavailable", direct=direct.get("reason", direct["state"]),
                    clustered=clustered.get("reason", clustered["state"]))
    rows = []
    require(len(direct["samples"]) == len(clustered["samples"]), "missing receiver cells")
    for ray, raster in zip(direct["samples"], clustered["samples"]):
        require(ray["full_xy"] == raster["full_xy"], "cross-arm receiver address mismatch")
        row = dict(full_xy=ray["full_xy"], direct_state=ray["state"], clustered_state=raster["state"])
        if ray["state"] == raster["state"] == "glass_excluded" and "depth" in raster:
            same = all(ray[k] == raster[k] for k in ("depth", "normal_rgb10"))
            row.update(state="matched_glass_exclusion" if same else "different_receiver")
        elif any(tap["state"] not in ("accepted_lit", "accepted_dark") for tap in (ray, raster)):
            row.update(state="no_pair")
        elif surface(ray) is None:
            row.update(state="unrecorded_surface")
        elif ray["class"] != raster["class"] or surface(ray) != surface(raster):
            row.update(state="different_receiver")
        else:
            a, b = ray["contribution_rgb"], raster["contribution_rgb"]
            row.update(state="matched_surface", receiver=ray["class"], direct_rgb=a, clustered_rgb=b,
                       direct_minus_clustered_rgb=[x-y for x, y in zip(a, b)])
        rows.append(row)
    matched = sum(r["state"] == "matched_surface" for r in rows)
    return dict(state="observed" if matched else "unavailable", matched=matched, samples=rows,
                matched_glass_exclusions=sum(r["state"] == "matched_glass_exclusion" for r in rows),
                scope="Saved diffuse samples at matching class, depth, normal and response. "
                      "Architectural glass exclusions show no diffuse ownership and do not measure forward lighting. "
                      "DI proposals may include additional dynamic lights. No lamp identity, frame total or parity claim.")


def direct_energy(active, reference, pair):
    """Compare effective diffuse sums only on the same nonempty submitted emitter set."""
    sources = active["submitted_di"], active["sky"], reference["sky"]
    if not all(s and "eligible_payload_sha256" in s for s in sources):
        return dict(state="unavailable", reason="no_payload_identity")
    if any(s["overflow"] for s in sources):
        return dict(state="unavailable", reason="light_list_overflow")
    if not all(s["eligible"] for s in sources):
        return dict(state="unavailable", reason="empty_light_list")
    if len({(s["eligible"], s["eligible_payload_sha256"]) for s in sources}) != 1:
        return dict(state="unavailable", reason="different_emitters")
    if reference.get("unclustered_eligible") != 0:
        return dict(state="unavailable", reason="incomplete_cluster_membership")
    taps = [t for t in pair.get("samples", ()) if t["state"] == "matched_surface"]
    if not taps:
        return dict(state="unavailable", reason="no_matched_surface")
    if not any(any(t["direct_rgb"]) or any(t["clustered_rgb"]) for t in taps):
        return dict(state="unavailable", reason="only_dark_receivers")
    differences = [abs(v) for t in taps for v in t["direct_minus_clustered_rgb"]]
    return dict(state="measured", path=active["path"], matched=len(taps),
                payload_sha256=sources[0]["eligible_payload_sha256"],
                mean_absolute_channel=sum(differences)/len(differences),
                maximum_absolute_channel=max(differences),
                direct_only=sum(bool(any(t["direct_rgb"])) and not any(t["clustered_rgb"]) for t in taps),
                clustered_only=sum(bool(any(t["clustered_rgb"])) and not any(t["direct_rgb"]) for t in taps),
                scope="Diffuse RGB at the paired surfaces in renderer units, including shadow and filter "
                      "differences. These samples measure deviations. Whole-frame parity remains unverified.")


def projected_energy(sources, index, ray, residual, reference):
    """Apply the saved response at this receiver to earlier irradiance stages."""
    if sources["state"] != "measured":
        return dict(state="unavailable", reason="missing_source_probes")
    tap = sources["samples"][index]
    require(tap["full_xy"] == ray["full_xy"], "source and composite address mismatch")
    if tap["state"] != "measured" or tap["evaluated_slots"] != sources["roster_slots"]:
        return dict(state="unavailable", reason="incomplete_source_probe")
    if not tap["supported"]:
        return dict(state="unavailable", reason="no_source_at_receiver")
    result = dict(state="projected", supported=tap["supported"], centre_visible=tap["centre_visible"],
                  prefilter=sources["prefilter"])
    for name, values in (("unshadowed", tap["unshadowed_rgb"]), ("centre_visible", tap["centre_visible_rgb"]),
                         ("prefilter", tap["prefilter_rgba"]), ("filtered", tap["filtered_rgba"])):
        rgb = [r + g*v for r, g, v in zip(residual, ray["response_gain"], values)]
        result[name + "_combined_rgb"] = rgb
        result[name + "_minus_clustered_rgb"] = [x - y for x, y in zip(rgb, reference)]
    return result


def combined_energy(active, reference, pair, energy):
    """Observe retained raster and the actual composite addition at one winning fragment."""
    if energy["state"] != "measured":
        return dict(state="unavailable", reason=energy["reason"])
    retained = active["clustered_receivers"]
    if retained.get("role") != "retained" or retained["state"] != "recorded":
        return dict(state="unavailable", reason="no_retained_raster",
                    detail=retained.get("reason", "not_recorded"))
    if active["unclustered_eligible"] != 0:
        return dict(state="unavailable", reason="incomplete_cluster_membership")
    if active["mode"]["gaps"]:
        return dict(state="unavailable", reason="requested_route_unavailable")
    if active["source_status"] not in ("sky_frame", "merged_list_requires_restir_inputs") or (
            reference["source_status"] != "standalone_inactive"):
        return dict(state="unavailable", reason="unsupported_light_list")
    if active["local_atlas"] != reference["local_atlas"]:
        return dict(state="unavailable", reason="different_shadow_route")
    direct = active["receiver_contributions"]["samples"]
    ordinary = reference["clustered_receivers"]["samples"]
    rows = []
    for i, match in enumerate(pair["samples"]):
        ray, raster, kept = direct[i], ordinary[i], retained["samples"][i]
        xy = match["full_xy"]
        require(kept["full_xy"] == xy, "retained and composite address mismatch")
        row = dict(full_xy=xy, state="unavailable")
        rows.append(row)
        if match["state"] == "matched_glass_exclusion" and kept["state"] == "glass_excluded" and all(
                kept.get(k) == ray[k] for k in ("depth", "normal_rgb10")):
            row.update(state="excluded", reason="glass")
            continue
        if ray["state"] == raster["state"] == kept["state"] == "no_composite_sample":
            row.update(state="excluded", reason="no_composite_sample")
            continue
        if match["state"] != "matched_surface":
            row.update(reason=match["state"])
            continue
        cls = match["receiver"]
        require(active["diffuse_classes"]["stochastic"] & RECEIVER_BITS[cls]
                and reference["diffuse_classes"]["clustered"] & RECEIVER_BITS[cls],
                "sampled class did not change diffuse owners")
        if kept["state"] not in ("accepted_lit", "accepted_dark"):
            row.update(reason="retained_" + kept["state"])
            continue
        if kept["class"] != cls or surface(kept) != surface(ray):
            row.update(reason="different_retained_receiver")
            continue
        residual, rgb, baseline = kept["contribution_rgb"], ray["contribution_rgb"], raster["contribution_rgb"]
        total = [x + y for x, y in zip(residual, rgb)]
        delta = [x - y for x, y in zip(total, baseline)]
        # Test the original operand too. A downstream zero gain could hide a second owner.
        overlap = any(kept["diffuse_rgb"]) or any(residual)
        projection = projected_energy(active["source_probes"], i, ray, residual, baseline)
        row.update(receiver=cls, retained_terms=kept["terms"], clustered_terms=raster["terms"],
                   overlap=overlap, retained_rgb=residual, direct_rgb=rgb, combined_rgb=total,
                   clustered_rgb=baseline, combined_minus_clustered_rgb=delta, projected=projection)
        if overlap:
            row.update(state="overlap")
        elif kept["terms"] != raster["terms"]:
            row.update(reason="different_raster_term_count")
        elif kept["terms"] > active["sky"]["eligible"]:
            row.update(reason="more_terms_than_eligible_lamps")
        elif ray["depth"] == 0 or max(ray["response"][:3]) <= 0 or not any(ray["response_gain"]):
            row.update(reason="missing_receiver_response")
        elif projection["state"] != "projected":
            row.update(reason=projection["reason"])
        else:
            row.update(state="different" if any(delta) else "equal")
    measured = [row for row in rows if row["state"] in ("different", "equal")]
    lit = sum(any(r["combined_rgb"]) and any(r["clustered_rgb"]) for r in measured)
    complete = bool(lit) and not any(r["state"] == "unavailable" for r in rows)
    ownership = "single" if complete else "incomplete"
    if any(r["state"] == "overlap" for r in rows):
        state = ownership = "overlap"
    elif any(r["state"] == "different" for r in rows):
        state = "different"
    else:
        state = "equal" if complete else "incomplete"
    return dict(state=state, ownership=ownership, path=active["path"], matched=len(measured),
                lit_both=lit, samples=rows,
                payload_sha256=energy["payload_sha256"],
                scope="Exact channel comparison of retained eligible diffuse plus the saved DI addition "
                      "against clustered diffuse at these receivers only. Projected values apply the same "
                      "response to earlier stages and independent lamp-centre rays. They cannot establish "
                      "final energy equality, temporal convergence or whole-frame coverage.")


def composite_probes(record, points, samples=None):
    require(len(record["samples"]) == len(points), "incomplete composite probes")
    glass = set()
    for i, (tap, xy) in enumerate(zip(record["samples"], points)):
        require(tap["full_xy"] == [2*x for x in xy], "wrong composite sample address")
        if tap["state"] == "no_composite_sample":
            require("contribution_rgb" not in tap, "missing composite sample carries light")
            continue
        if tap["state"] == "glass_excluded":
            require(set(tap) == {"state", "full_xy", "depth", "normal_rgb10"},
                    "glass exclusion carries a DI contribution")
            checked_geometry(tap, samples, i, glass=True)
            glass.add(tuple(xy))
            require(len(glass) <= record["glass_excluded"], "glass tap without excluded pixels")
            continue
        if surface(tap) is not None and tap["class"] == "people":
            checked_geometry(tap, samples, i)
        gain, received, applied = (tap[k] for k in ("response_gain", "upsampled_rgb", "contribution_rgb"))
        require(all(xyz(v) and min(v) >= 0 for v in (gain, received, applied))
                and all(math.isclose(x*y, z, rel_tol=1e-5, abs_tol=1e-8) for x, y, z in zip(gain, received, applied)),
                "DI composite contribution mismatch")
        bucket = {"zero_response": "no_response", "rejected": "dark_footprint",
                  "rejected_with_positive_tap": "rejected_taps", "accepted_dark": "accepted_dark",
                  "accepted_lit": "positive"}.get(tap["state"])
        require(bucket and record["classes"][tap["class"]].get(bucket, 0) > 0
                and (max(applied) > 0) == (bucket == "positive"), "wrong composite sample class or state")


def inputs(path, di, routes, size, uv, frame, check):
    """Read the compacted frame headers, not the padded GPU staging layout."""
    data = path.read_bytes()
    counts, views, seed = di["counts"], di["views"], di["first_seed"]
    half = [max(n//2, 1) for n in size]
    points = [[min(n-1, p//2) for p, n in zip(address(v, size), half)] for v in uv]
    require(di["file"] == path.name and len(data) == di["bytes"]
            and check["sha256"] == di["sha256"] == digest(data), "DI payload digest")
    require(di["source"] == "standalone_restir_di" and di["scene_frame"] == frame
            and di["frames"] == len(counts) == len(views) == FRAMES
            and di["size"] == half + size and check["probes"] == di["half_xy"] == points,
            "DI scene, extent or sample addresses")
    require(count(seed) and all(map(count, counts)) and routes["dispatch"] == (seed+FRAMES-1) % 2**32
            and (min(counts), max(counts)) == (check["min_lights"], check["max_lights"]),
            "DI count or dispatch mismatch")
    ordered = di["ordered_proposals"]
    fresh = routes["fresh_pick"]
    split = di["split_direct"]
    version = 4 if fresh else 3 if ordered and split else 2 if ordered else 1
    require(check["schema"] == di["schema"] == f"restir-shot-v{version}"
            and ordered is routes["ordered"] and split is (routes["path"] == "split_direct")
            and di["merged"] == (routes["source_list"] == "merged_dynamic")
            and di["final_visibility"] is routes["final_visibility"], "DI route or schema mismatch")
    require(routes["active_size"] == size == routes["allocation_size"], "DI viewport mismatch")
    at = 0
    for i, (raw, view) in enumerate(zip(counts, views)):
        require(at + 212 <= len(data), "DI truncated header")
        require(view["active"] == size and view["parity"] == (views[0]["parity"] ^ (i & 1))
                and (not i or view["allocation"] == size and view["had_history"] is True
                     and view["previous"] == size), f"DI view chain at {i}")
        # RestirUniform.size, params.x and the count after the 16-byte sky record.
        dims = struct.unpack_from("<5I", data, at + 144)
        require(list(dims[:4]) == di["size"] and dims[4] == (seed+i) % 2**32
                and struct.unpack_from("<I", data, at+208)[0] == raw, f"DI frame header at {i}")
        base = at + 212
        at += 212 + min(raw, 1024) * (68 if ordered else 64)
    require(di["sample_from"] == FRAMES-7 and len(data) == at + 8*len(uv)*(32 if fresh else 64),
            "DI probe record length")
    if "source_probes" in di:
        require(di["shadow_history"] is routes["shadow_history"], "DI probe history disagrees with route")
    final = census(di["final_list"])
    require(final["attempted"] == counts[-1], "DI final light census")
    if "eligible_payload_sha256" in final:
        words = di["final_list"]["eligible_words"]
        records = [data[base+64*i:base+64*(i+1)] for i in range(final["kept"])
                   if words[i//32] & (1 << (i % 32))]
        require(digest(b"".join(sorted(records))) == final["eligible_payload_sha256"],
                "DI payload differs from submitted light records")
    return final, source_probes(di, data, base, frame, points)


def positive_receiver_pixel(sample, size, supported, key):
    pixel = sample.get("pixel") if isinstance(sample, dict) else None
    require(supported and isinstance(pixel, list) and len(pixel) == 2
            and all(count(p) and p < d for p, d in zip(pixel, size))
            and xyz(sample.get("linear_rgb")) and min(sample["linear_rgb"]) >= 0
            and max(sample["linear_rgb"]) > 0, f"invalid positive DI sample for {key}")
    return tuple(pixel)


def receiver_contributions(di, routes, actual, frame, size, samples=None):
    """Saved-frame DI observations are separate from the earlier pre-filter probes."""
    if not routes["active"]:
        return dict(state="unavailable", reason=routes["fallback_reason"])
    if "receiver_contributions" not in di:
        return dict(state="unavailable", reason="not_recorded")
    record = di["receiver_contributions"]
    if record["state"] == "unavailable":
        require(record.get("reason") and "classes" not in record, "missing receiver fallback")
        return record
    require(record["state"] == "measured" and type(record["tagged"]) is bool
            and record["scene_frame"] == frame and record["size"] == size
            and record["eligible_lights"] == actual["eligible"] and count(record["vehicle_slots"])
            and record["vehicle_slots"] == routes["vehicle_slots"], "stale DI receiver frame or support")
    require(count(record["glass_excluded"]) and count(record["no_primary"]), "invalid excluded pixels")
    total = record["glass_excluded"] + record["no_primary"]
    classes = record["classes"]
    opaque = "opaque" if record["tagged"] else "unclassified_opaque"
    require(set(classes) == {opaque, "props", "vehicles", "people"}, "unknown DI receiver class")
    bins = ("no_response", "dark_footprint", "rejected_taps", "accepted_dark", "positive")
    # Historical shots have no edge fields. New shots report them together
    # for each measured class, as subsets of rejected half-grid footprints.
    edge_fields = {"edge_recovered", "edge_recovered_lit", "edge_recovered_sample"}
    has_edges = any(edge_fields.intersection(row) for row in classes.values())
    half = [max(1, n//2) for n in size]
    recovered = 0
    filtered_pixels, edge_pixels = set(), set()
    for index, key in enumerate((opaque, "props", "vehicles", "people")):
        row = classes[key]
        if not record["tagged"] and key in ("props", "vehicles"):
            require(row["state"] == "unavailable" and row["reason"] == "no_class_channel"
                    and "pixels" not in row and not edge_fields.intersection(row),
                    "unsupported receiver class counted")
            continue
        routed = bool(routes["eligible_diffuse_routes"]["stochastic"] & (1 << index))
        n = row["pixels"]
        require(count(n) and (routed or n == 0) and all(count(row[k]) for k in bins)
                and n == sum(row[k] for k in bins) and count(row["nearest_accepted"])
                and row["nearest_accepted"] <= row["accepted_dark"] + row["positive"],
                f"invalid receiver counts for {key}")
        total += n
        supported = actual["eligible"] and (key != "vehicles" or record["vehicle_slots"])
        sample = row["sample"]
        if row["positive"]:
            filtered_pixels.add(positive_receiver_pixel(sample, size, supported, key))
        else:
            require(sample is None, f"unexpected DI sample for {key}")
        if has_edges:
            require(edge_fields.issubset(row), f"incomplete edge coverage for {key}")
            edges, lit = row["edge_recovered"], row["edge_recovered_lit"]
            require(count(edges) and count(lit)
                    and lit <= edges <= row["dark_footprint"] + row["rejected_taps"],
                    f"invalid edge coverage for {key}")
            recovered += edges
            sample = row["edge_recovered_sample"]
            if lit:
                pixel = positive_receiver_pixel(sample, size, supported, key)
                require(pixel not in edge_pixels and any(p % 2 or p//2 >= h for p, h in zip(pixel, half)),
                        f"shared or anchored edge sample for {key}")
                edge_pixels.add(pixel)
            else:
                require(sample is None, f"unexpected edge sample for {key}")
        if not routed:
            state = "no_vehicle_slots" if key == "vehicles" and not record["vehicle_slots"] else "no_receiver_list"
        elif not n:
            state = "no_pixels"
        elif n == row["no_response"]:
            state = "no_diffuse_response"
        elif not actual["eligible"]:
            state = "no_eligible_lights"
        else:
            state = next(k for k in reversed(bins) if row[k])
        require(row["state"] == state, f"wrong DI receiver state for {key}")
    require(total == size[0]*size[1], "incomplete DI composite coverage")
    require(recovered <= total - half[0]*half[1] and not edge_pixels.intersection(filtered_pixels),
            "edge recovery overlaps filtered coverage")
    if "samples" in record:
        composite_probes(record, di["half_xy"], samples)
    return record


def fixed_command(run, shot):
    """Match the pinned proof request after the native launcher expands play defaults."""
    from .grove_proof import binary

    sha = binary(shot, run["commit"])
    require(sha == run.setdefault("exe_sha256", sha), "executable changed between poses")
    args = run["args"].copy()
    line = shot["command_line"]
    require(isinstance(line, list) and len(line) >= len(args) + 3
            and all(isinstance(x, str) for x in line) and line[-2] == "--out", "missing native command")
    for key, path in run["captures"].items():
        args[args.index(key)+1] = str(Path(line[-1]) / path)
    prefix = line[1:-len(args)-2]
    require(line[-len(args)-2:-2] == args and not {"--shots", "--settings-layer", "--out"} & set(prefix),
            "native command differs from fixed-light request")
    # Prefixes are recorded by the engine, never inferred from the current checkout.
    require(prefix == run.setdefault("defaults", prefix), "play defaults changed between poses")
    return line


def direct_route(routes, command, reference):
    """Mirror the guards on the native split and penumbra pipelines."""
    ownership = routes["eligible_diffuse_routes"]
    bits = RECEIVER_BITS
    a, b, c = [ownership[k] for k in ("clustered", "stochastic", "path_trace")]
    require(all(map(count, (a, b, c))) and ownership["bits"] == bits and all(map(count, ownership["bits"].values()))
            and c == 0
            and a | b == 15 and not a & b and (not b if reference else b & 1),
            "overlapping or missing diffuse ownership")
    for key, bit in bits.items():
        require(routes[key]["owner"] == ("megalights" if b & bit else "raster"),
                f"wrong diffuse owner for {key}")
    require(routes.get("translucent") == dict(owner="forward", reason="no_opaque_diffuse")
            and routes.get("hair") == dict(owner="material", reason="strand_lobe", opaque_people_base=routes["people"]),
            "wrong translucent or strand ownership")
    people_reason = "opaque_diffuse" if b & 8 else "disabled" if reference else "no_opaque_list"
    require(routes["people"].get("reason") == people_reason and (not b & 8 or people_supported(command, False)),
            "unavailable opaque people route or wrong fallback reason")
    require(count(routes["vehicle_slots"]) and bool(routes["vehicle_slots"]) == bool(b & 4),
            "vehicle slots disagree with diffuse ownership")

    def enabled(key):
        return not reference and flag(command, key) is True

    limited = routes["history_validation"] == "fresh_only_device_limits"
    ordered = enabled("restir-ordered-proposals") and not limited
    visible = enabled("restir-final-visibility")
    split = enabled("restir-split-direct") and ordered and visible
    fresh = split and enabled("lamp-pick-fresh")
    history = fresh and enabled("lamp-shadow-history")
    expected = dict(ordered=ordered, final_visibility=visible, fresh_pick=fresh, shadow_history=history,
                    tube_shadows=split and enabled("lamp-tube-shadows"),
                    top_shadows=fresh and enabled("lamp-top-shadows"))
    path = "clustered" if reference else "split_direct" if split else "stochastic"
    validation = ("unavailable" if reference else "fresh_shadow_share" if history else
                  "fresh_only" if fresh else "ordered_rank_payload" if ordered else
                  "fresh_only_device_limits" if limited else "raw_slot_payload")
    require(routes["path"] == path and routes["history_validation"] == validation
            and all(routes[k] is v for k, v in expected.items()),
            f"DI route differs from launch and device support (expected {path})")
    require(not reference or routes["fallback_reason"] == "disabled" and routes["dispatch"] is None,
            "reference did not disable standalone DI")
    gaps = []
    if limited and enabled("restir-ordered-proposals"):
        gaps.append("fresh_only_device_limits")
    if enabled("restir-split-direct") and not split:
        gaps.append("split_direct_requires_ordering_and_final_visibility")
    for key, field in (("lamp-pick-fresh", "fresh_pick"), ("lamp-shadow-history", "shadow_history"),
                       ("lamp-tube-shadows", "tube_shadows"), ("lamp-top-shadows", "top_shadows")):
        if enabled(key) and not expected[field]:
            gaps.append(f"{key} prerequisites unavailable")
    return dict(**expected, history_validation=validation, gaps=gaps)


def contact_receipt(shot, spec, entry, compare_contact):
    end = shot["rendering_at_shot_end"]
    status = end["lumen"]["gi_contact"]
    requested = flag(shot["command_line"], "gi-contact") is True
    active, room = status["active"], end["room_contact_shade"]
    require(status["requested"] is requested and type(active) is bool and end["gi_contact"] is active
            and count(room) and (not active or requested and room == 0 and status["compiled"] is True),
            "inconsistent contact shading routes")
    if not compare_contact:
        return dict(active=active, room_contact_shade=room, reason=status["reason"])

    # An enabled switch or a submitted GI pass alone says nothing about corrections.
    from . import lumen_receipts

    gi, window = shot["rt"]["gi"], shot["rt"]["shot"]["gi"]
    require(gi["asked"] is True and gi["live"] is True and window["frames"] == window["traced_frames"] == FRAMES
            and gi["stats"]["gi_contact_frames"] == status["submitted_frames"]
            and room == 0,
            "expected traced GI without separate room contact shading")
    require(status["compiled"] is requested and active is requested
            and count(status["submitted_frames"]) and bool(status["submitted_frames"]) == requested
            and status["reason"] == (None if requested else "not requested"),
            f'GI contact route unavailable or mismatched ({status.get("reason")})')
    saved = lumen_receipts.light(shot, spec, entry, FRAMES)
    correction = saved["tasks"]["P-L15"]
    require(saved["state"] == "recorded"
            and (correction["state"] == "measured" if requested else correction["counters"] is None),
            "missing GI correction or stale disabled evidence")
    return dict(active=requested, correction=correction, config=gi["config"])


def lighting(folder, name, shot, frame, size, check, run):
    reference = run["reference"]
    command = fixed_command(run, shot)
    direct = shot["direct_lighting"]
    routes = direct["routes"]
    active = routes["active"]
    reason = routes["fallback_reason"]
    require(active is (not reference) and (reason is None if active else isinstance(reason, str) and reason),
            f"unexpected DI state (requested={not reference}, active={active}, fallback={reason})")
    mode = direct_route(routes, command, reference)
    ownership = routes["eligible_diffuse_routes"]
    probes_seen = probes(shot["light_samples"], direct["receiver_probes"], size, frame, active)
    sky = direct["sky_frame"]
    gathered = census(sky) if sky is not None else None
    if gathered:
        require(sky["clustered_eligible"] + sky["unclustered_eligible"] == sky["eligible"]
                and sum(shot["light_lists"]["gathered_by_kind"].values()) == sky["kept"],
                "sky light cluster count")
    if sky is None:
        source = "regional_view"
    elif routes.get("sources_suppressed"):
        source = "sources_suppressed"
    elif not active:
        source = "standalone_inactive"
    elif routes["source_list"] == "merged_dynamic":
        source = "merged_list_requires_restir_inputs"
    elif routes["source_list"] == "sky_frame":
        source = "sky_frame" if sky["eligible"] else "empty_support"
    else:
        source = "unknown_list"
    require(source == direct["source_status"], "wrong DI source status")
    data = folder / (name + ".restir.bin")
    di = shot["taa"].get("restir_inputs")
    actual = None
    if reference:
        require(check["reference"] is True and not di and not data.exists(), "stochastic evidence on reference")
    else:
        actual, sources = inputs(data, di, routes, size, UV, frame, check)
        if routes["source_list"] == "sky_frame" and gathered:
            require(actual == gathered and di["final_list"]["eligible_words"] == sky["eligible_words"],
                    "DI and shared sky support differ")
    return dict(requested=not reference, active=active, fallback=reason, path=routes["path"],
                mode=mode, diffuse_classes={k: ownership[k] for k in ("clustered", "stochastic", "path_trace")},
                receiver_ownership=dict(people_requested=flag(command, "rt-people-receivers") is True,
                                        people=routes["people"], translucent=routes["translucent"],
                                        hair=routes["hair"]),
                source_status=direct["source_status"], sky=gathered, submitted_di=actual,
                unclustered_eligible=sky["unclustered_eligible"] if gathered else None,
                local_atlas=direct["local_atlas"], receiver_masks=probes_seen,
                source_probes=dict(state="unavailable", reason=reason) if reference else sources,
                clustered_receivers=clustered_receivers(shot["light_samples"], routes, size, frame, command, di),
                receiver_contributions=receiver_contributions(di, routes, actual, frame, size, shot["light_samples"]))


def plan(folder):
    def load(path):
        return json.loads((folder / path).read_bytes())

    info = load("inputs.json")
    args, meta, camera = info["args"], info["light_check"], info["camera"]
    reference = meta["reference"]
    require(type(reference) is bool and meta["frames"] == FRAMES and meta["probes"] == "renderer defaults"
            and "--shots" in args and flag(args, "restir-di") is (not reference)
            and all(flag(args, k) for k in
            ("scene-light-capture", "light-samples", "play-look")), "wrong fixed-light request")
    require(camera["path"] == "capture/shots.json", "missing recorded camera path")
    raw = (folder / camera["path"]).read_bytes()
    require(digest(raw) == camera["sha256"], "camera digest mismatch")
    poses = json.loads(raw)
    names = [p["name"] for p in poses]
    require(len(names) >= 2 and all(n and Path(n).name == n and n not in (".", "..") for n in names)
            and len(set(names)) == len(names) and names == meta["poses"], "missing or duplicate poses")
    if not (folder / "light-check.json").is_file():
        # A failed request can still leave a reason in a partial shot. It
        # is useful for diagnosis, never evidence of a completed run.
        failures = {}
        for name in names:
            if (folder / (name+".json")).is_file():
                shot = load(name+".json")
                routes = shot.get("direct_lighting", {}).get("routes", {})
                vsm = shot.get("taa", {}).get("feedback", {}).get("virtual_shadow_maps", {})
                failures[name] = dict(direct=routes.get("fallback_reason"), vsm=vsm.get("fallback_reason"))
        raise ValueError(f"Incomplete fixed-light run, no light-check.json. Fallbacks {failures}")
    checks = load("light-check.json")
    require([r["name"] for r in checks] == names, "receipt poses disagree with camera plan")
    commits = list(info["commits"].values())
    require(len(commits) == 1 and isinstance(commits[0], str) and len(commits[0]) == 40
            and all(c in "0123456789abcdef" for c in commits[0]), "missing release revision")
    common = [a for a in args if a not in ("--restir-di", "--no-restir-di",
                                          "--virtual-shadow-maps", "--no-virtual-shadow-maps")]
    common[common.index("--shots")+1] = camera["sha256"]
    captures = {"--shots": camera["path"]}
    controls = args.copy()
    controls[controls.index("--shots")+1] = camera["sha256"]
    if "--settings-layer" in args:
        layer = info["layer"]
        require(layer["path"] == "capture/settings-layer.json"
                and digest((folder / layer["path"]).read_bytes()) == layer["sha256"], "settings layer mismatch")
        captures["--settings-layer"] = layer["path"]
        controls[controls.index("--settings-layer")+1] = layer["sha256"]
    require(flag(args, "megalights") is None and all(args.count(k) == 1 for k in captures)
            and all(args.count("--"+key) + args.count("--no-"+key) <= 1 for key in CONTRASTS),
            "ambiguous fixed-light controls")
    settings = folder / "settings.json"
    return dict(folder=folder, poses=poses, checks=checks, commit=commits[0], common=common,
                args=args, controls=controls, captures=captures,
                settings=digest(settings.read_bytes()) if settings.exists() else None,
                reference=reference, requested=flag(args, "virtual-shadow-maps"))


def pose(run, i):
    spec, entry, folder = run["poses"][i], run["checks"][i], run["folder"]
    name = spec["name"]
    shot = json.loads((folder / (name + ".json")).read_bytes())
    taa = shot["taa"]
    scene = taa["scene_light"]
    require(shot["input"] == spec and shot["name"] == name and shot["file"] == scene["png"] == name+".png"
            and scene == json.loads((folder / (name+".scene.json")).read_bytes()),
            "shot or linear sidecar belongs to a different pose")
    camera = {**shot["resolved"], **shot.get("resolved_framed", {})}
    key = [*camera["eye"], camera["yaw_rad"], camera["pitch_rad"], camera["fov_y_deg"]]
    require(len(key) == 6 and all(map(finite, key)) and finite(shot["time_of_day"]), "invalid camera")
    frame = scene["frames_noted"]
    require(count(frame) and entry["frame"] == frame >= FRAMES
            and taa["frames"] == taa["fixed_frames"] == FRAMES, "wrong saved frame")
    size, y, stats = linear(folder / (name+".scene.pfm"), scene)
    with (folder / (name+".png")).open("rb") as f:
        header = f.read(24)
    require(len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
            and list(struct.unpack(">II", header[16:])) == size, "PNG and PFM dimensions disagree")
    shadow = pages(taa["feedback"]["virtual_shadow_maps"], shot["direct_lighting"]["vsm"], run["requested"])
    lights = lighting(folder, name, shot, frame, size, entry, run)
    row = dict(name=name, camera=key, time_of_day=shot["time_of_day"], weather=shot["weather"], size=size,
               frame=frame, vsm=shadow, lights=lights, linear=stats)
    if run.get("contrast"):
        row["gi_contact"] = contact_receipt(shot, spec, entry, run["contrast"] == "gi-contact")
    return row, y


CONTRASTS = ("restir-di", "virtual-shadow-maps", "gi-contact")


def fixed_contrast(a, b):
    changed = [k for k in CONTRASTS if flag(a["args"], k) != flag(b["args"], k)]
    require(len(changed) == 1 and all(flag(r["args"], changed[0]) is not None for r in (a, b)),
            "expected exactly one explicit on/off lighting contrast")
    switch = changed[0]
    if switch == "gi-contact":
        require(flag(a["args"], "devlogs") is True, "GI contact contrast requires --devlogs")

    def unchanged(run):
        return [arg for arg in run["controls"] if arg not in ("--"+switch, "--no-"+switch)]
    require(unchanged(a) == unchanged(b) and all(a[k] == b[k] for k in ("settings", "commit")),
            "unmatched release inputs")
    return switch


def verify(folder, against=None):
    runs = [plan(Path(path)) for path in (folder, against) if path is not None]
    contrast = fixed_contrast(*runs) if len(runs) == 2 else None
    for run in runs:
        run["contrast"] = contrast
    gaps = set()
    previous = [0] * len(runs)
    results = []
    for i, spec in enumerate(runs[0]["poses"]):
        shots, images = [], []
        for j, run in enumerate(runs):
            try:
                row, image = pose(run, i)
                require(row["frame"] >= previous[j]+FRAMES, "reused or overlapping frame window")
                previous[j] = row["frame"]
            except (KeyError, ValueError, TypeError, IndexError, OSError, EOFError) as exc:
                raise ValueError(f'{run["folder"]}/{spec["name"]}: {exc}') from exc
            gaps.update(row["lights"]["mode"]["gaps"])
            vsm = row["vsm"]
            if vsm["requested"] is True and not vsm["active"]:
                gaps.add("VSM unavailable: " + vsm["fallback"])
            if vsm["requested"] is False:
                require(vsm["fallback"] == "disabled", "disabled VSM route unconfirmed")
            shots.append(row)
            images.append(image)
        result = {"shot": shots[0]}
        if len(shots) == 2:
            a, b = shots
            require(all(a[k] == b[k] for k in ("name", "camera", "time_of_day", "weather", "size")),
                    f'{a["name"]} actual camera or conditions differ')
            require(all(runs[0][k] == runs[1][k] for k in ("defaults", "exe_sha256")),
                    "unmatched native play defaults or executable")
            if contrast == "gi-contact":
                require(a["gi_contact"]["config"] == b["gi_contact"]["config"], "unmatched traced GI settings")
            else:
                require(a["gi_contact"] == b["gi_contact"], "unmatched contact shading routes")
            if contrast != "restir-di":
                require(all(a["lights"][k] == b["lights"][k]
                            for k in ("path", "mode", "diffuse_classes", "source_status")),
                        "unmatched DI ownership or route")
            else:
                on, off = (a, b) if a["lights"]["active"] else (b, a)
                result["receiver_comparison"] = compare_receivers(on["lights"], off["lights"])
                energy = direct_energy(on["lights"], off["lights"], result["receiver_comparison"])
                result["direct_energy"] = energy
                combined = combined_energy(on["lights"], off["lights"], result["receiver_comparison"], energy)
                result["combined_energy"] = combined
                if combined["state"] != "equal":
                    gaps.add(f'{a["name"]}: {combined.get("reason", combined["state"])}')
            if contrast != "virtual-shadow-maps":
                require(all(a["vsm"][k] == b["vsm"][k] for k in ("active", "allocated", "layout")),
                        "unmatched VSM route")
            result["against"] = b
            x, y = images
            result["linear_difference_cd_m2"] = dict(
                mean_absolute=sum(abs(u-v) for u, v in zip(x, y))/len(x),
                mean_signed=(sum(x)-sum(y))/len(x))
        results.append(result)
    return dict(commit=runs[0]["commit"], poses=results, contrast=contrast,
                state="partial" if gaps else "observed", gaps=sorted(gaps), scope=[
        "Fixed submitted views only. VSM depth feedback accepted during convergence can lag its draw.",
        "Light eligibility is before range and visibility. Probe masks describe four samples before filtering.",
        "Centre rays at individual receivers exclude tube jitter and filtering. They do not identify spatial winners.",
        "Receiver contributions count the saved diffuse addition before blending when instrumented.",
        "GI contact compares saved corrections and traced controls. A shared receiver or corner is not implied.",
        "Linear differences cover the whole image. Stills cannot prove isolated lamp energy, motion or temporal noise.",
    ])


# Requested editor images use an independent presentation clock per launch.
# The earlier *.renderer.json surveys cannot stand in for an image's atlas.
ATLAS_CLASSES = ("lamp", "moving_lamp", "headlight")
CASTERS = ("city", "props", "agents", "grove")


def atlas_args(args):
    common, switches = [], {}
    seq = iter(range(len(args)))
    for i in seq:
        arg = args[i]
        key = arg.removeprefix("--").removeprefix("no-")
        if key not in ("light-shadows", "headlight-shadows", "light-shadow-moving"):
            common.append(arg)
            continue
        enabled = not arg.startswith("--no-")
        if enabled and key != "light-shadow-moving" and i+1 < len(args) and args[i+1].isdigit():
            enabled = int(args[next(seq)]) != 0
        switches[key] = enabled
    return common, switches


def atlas_limits(atlas):
    overflow = {}
    for name, data in [("gather", atlas["gather"]), *atlas["map_commands"].items()]:
        gather = name == "gather"
        demand, stored, cap, excess = (data[k] for k in (
            "raw" if gather else "demand", "stored" if gather else "records", "capacity", "overflow"))
        require(all(map(count, (demand, stored, cap, excess))) and cap > 0
                and stored == min(demand, cap) and excess == demand-stored, f"invalid {name} capacity")
        if gather:
            require(data["saturated"] is (demand >= cap), "invalid gather saturation")
        if excess:
            overflow[name] = excess
    excess = atlas["headlight_candidate_overflow"]
    require(count(excess), "invalid candidate overflow")
    if excess:
        overflow["headlight_candidates"] = excess
    return overflow


def xyz(values):
    return isinstance(values, list) and len(values) == 3 and all(map(finite, values))


def atlas_measurement(atlas, frame):
    """Reconstruct depth-linked maps and draw counts from individual tiles."""
    overflow = atlas_limits(atlas)
    tiles = atlas["tiles"]
    require(isinstance(tiles, list) and len(tiles) <= 60, "invalid atlas size")
    totals = {("moving_lamp" if group == "lamp" and k == "grove" else group)+"_"+k: [0, 0]
              for group in ("lamp", "headlight") for k in CASTERS}
    linked = dict.fromkeys(ATLAS_CLASSES, 0)
    sample = atlas["vehicle_sample_size"]
    require(count(sample) and sample <= 32 and type(atlas["vehicle_sample_current"]) is bool
            and (atlas["vehicle_sample_current"] or sample == 0), "invalid vehicle sample")
    enabled = atlas["map_assignments_enabled"]
    require(type(enabled) is bool, "missing map assignment state")
    seen, slots, identities, observations = set(), {}, {}, {}
    winners = identified = draws = lamps = 0
    rejections = {}
    for t in tiles:
        index, cls = t["tile"], t["class"]
        require(count(index) and index < 60 and index not in seen and cls in linked, "invalid or duplicate tile")
        seen.add(index)
        selected, redrawn = t["selected"], t["redrawn"]
        beam = cls == "headlight"
        require(xyz(t["origin_m"]) and type(selected) is bool and type(redrawn) is bool
                and (cls == "lamp" or selected and redrawn), "invalid tile owner or redraw")
        winners += beam
        lamps += selected and not beam
        n, depth, checksum = t["nonclear_texels"], t["axial_depth_m"], t["depth_checksum"]
        require(count(n) and n <= 512**2 and count(checksum) and checksum < 2**32, "invalid depth count")
        if n:
            require(isinstance(depth, list) and len(depth) == 2 and all(map(finite, depth))
                    and 0 < depth[0] <= depth[1], "invalid axial depth")
        else:
            require(depth is None and checksum == 0, "depth on clear tile")
        links = t["clustered_assignments"]
        require(count(links) and (not links or enabled and selected), "unowned map link")
        live = enabled and selected and n > 0 and links > 0
        require(t["linked_with_depth"] is live, "incorrect depth link")
        linked[cls] += live
        records = t["redraw_casters"]
        require(isinstance(records, dict) and (redrawn or not records)
                and (not redrawn or not n or records), "missing or stale caster draws")
        for kind, row in records.items():
            group = cls if kind == "grove" or beam else "lamp"
            key = group+"_"+kind
            require(key in totals and count(row["records"]) and 0 < row["records"]
                    and count(row["triangles"]) and row["triangles"] >= row["records"], "invalid caster draw")
            totals[key][0] += row["records"]
            totals[key][1] += row["triangles"]
        casters, owner = t["vehicle_casters"], t["headlight_owner"]
        require(isinstance(casters, list) and len(casters) <= records.get("agents", {}).get("records", 0),
                "unsubmitted vehicle caster")
        draws += len(casters)
        if owner is not None:
            require(beam and live and links == 2 and t["owner_rejection"] is None, "invalid headlight owner")
            identified += 1
        elif beam:
            require(isinstance(t["owner_rejection"], str) and t["owner_rejection"], "missing winner rejection")
            rejections[index] = t["owner_rejection"]
        occupied = set()
        for role, vehicle in [("caster", c) for c in casters] + ([("owner", owner)] if owner is not None else []):
            kind, key, slot = vehicle["kind"], vehicle["key"], vehicle["upload_slot"]
            require(kind in ("regional_traffic", "corridor", "player_vehicle", "parked")
                    and isinstance(key, str) and len(key) == 16 and all(c in "0123456789abcdef" for c in key)
                    and count(slot) and slot not in occupied and count(vehicle["model"])
                    and xyz(vehicle["position_m"]) and finite(vehicle["speed_m_s"]), "invalid vehicle identity")
            occupied.add(slot)
            require(slots.setdefault(slot, vehicle) == vehicle
                    and identities.setdefault((kind, key), slot) == slot, "conflicting vehicle upload")
            if live and not overflow:
                identity = (role, cls, kind, key)
                if role == "owner":
                    require(identity not in observations, "duplicate headlight winner")
                observations[identity] = dict(frame=frame, tile=index, model=vehicle["model"],
                                              position_m=vehicle["position_m"], speed_m_s=vehicle["speed_m_s"])
    require(len(slots) <= sample, "identity outside current vehicle sample")
    commands = atlas["map_commands"]
    require(commands.keys() == totals.keys(), "incomplete caster commands")
    for name, (records, triangles) in totals.items():
        cmd = commands[name]
        require(cmd["records"] == records and count(cmd["triangles"]) and cmd["triangles"] == triangles
                and count(cmd["indirect_vertices"]) and cmd["indirect_vertices"] == triangles*3,
                f"{name} disagrees with tile draws")
    expected = dict(selected_vehicles=winners, identified_headlights=identified, identified_vehicle_draws=draws,
                    linked_tiles_with_depth=sum(linked.values()),
                    agent_draws=totals["lamp_agents"][0]+totals["headlight_agents"][0])
    require(all(count(atlas[k]) and atlas[k] == n for k, n in expected.items())
            and count(atlas["selected_lamp_count"]) and lamps <= atlas["selected_lamp_count"] <= 48
            and winners <= 8, "atlas totals disagree with tiles")
    state = "partial" if overflow else "measured" if sum(linked.values()) else "fallback"
    return dict(state=state, linked=linked, overflow=overflow, assignments=enabled,
                selected_vehicles=winners, identified_headlights=identified, owner_rejections=rejections,
                agent_draws=expected["agent_draws"], identified_vehicle_draws=draws), observations


def atlas_run(folder):
    def load(name):
        return json.loads((folder / name).read_bytes())

    info = load("inputs.json")
    args = info["args"]
    require(info.get("editor_check") is True and info.get("atlas_check") is True and "--play" in args,
            "expected a native --play --editor-check --atlas-check report")
    commits = list(info["commits"].values())
    require(len(commits) == 1 and len(commits[0]) == 40
            and all(c in "0123456789abcdef" for c in commits[0]), "missing release revision")
    common, switches = atlas_args(args)
    settings = folder / "settings.json"
    setup = (commits[0], common, digest(settings.read_bytes()) if settings.is_file() else None)
    frames, poses, history, motion = {}, {}, {}, {}
    previous = seq = 0
    for row in load("editor.json"):
        if "image" not in row:
            continue
        name, rev, frame = row["image"], row["revision"], row["frame"]
        require(isinstance(name, str) and name and name == Path(name).name and name not in frames,
                "missing or duplicate editor image")
        try:
            require(isinstance(rev, str) and rev and count(frame) and frame > previous, "stale presentation")
            previous = frame
            camera = row["camera"]
            require(row["viewport"] == [1920, 1080] and xyz(camera["eye_m"]) and xyz(camera["forward"])
                    and finite(camera["fov_y_deg"]) and 0 < camera["fov_y_deg"] < 180, "invalid native camera")
            with (folder / (name+".png")).open("rb") as image:
                require(image.read(24) == b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sII", 13, b"IHDR", *row["viewport"]),
                        "missing native image or mismatched dimensions")
            poses[name] = (camera, row["viewport"], row["panel"])
            wrapper = load(name+".atlas.json")
            atlas = wrapper["atlas"]
            require(wrapper["revision"] == rev and count(wrapper["presented_frame"]) and count(atlas["frame"])
                    and wrapper["presented_frame"] == frame == atlas["frame"], "atlas presentation mismatch")
            status = atlas["status"]
            if status == "measured":
                require(count(atlas["atlas_sequence"]) and atlas["atlas_sequence"] > seq, "stale atlas sequence")
                seq = atlas["atlas_sequence"]
                result, observations = atlas_measurement(atlas, frame)
                for identity, item in observations.items():
                    old = history.get(identity)
                    if (old and old["model"] == item["model"] and old["position_m"] != item["position_m"]
                            and (old["speed_m_s"] or item["speed_m_s"])):
                        role, cls, kind, key = identity
                        motion.setdefault(identity, dict(role=role, tile_class=cls, kind=kind, key=key,
                                                         first=old, second=item))
                    history[identity] = item
            else:
                require(status in ("unavailable", "read_failed", "unpaired_pass", "layout_changed",
                                   "regional_view", "no_shadow_sources", "disabled")
                        and not ({"tiles", "identified_headlights", "linked_tiles_with_depth"} & atlas.keys()),
                        "invalid fallback receipt")
                if status == "layout_changed":
                    seq = 0
                state = {"disabled": "disabled", "regional_view": "fallback", "no_shadow_sources": "fallback"}
                result = dict(state=state.get(status, "unavailable"), reason=atlas.get("reason") or status)
            frames[name] = dict(frame=frame, revision=rev, status=status, **result)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
            raise ValueError(f"{folder}/{name}: {exc}") from exc
    require(frames and {p.name for p in folder.glob("*.atlas.json")} == {n+".atlas.json" for n in frames},
            "missing editor images or unpaired atlas records")
    return dict(commit=commits[0], switches=switches, frames=frames, motion=list(motion.values())), setup, poses


def verify_atlas(folder, against=None):
    run, setup, poses = atlas_run(Path(folder))
    frames = run["frames"]
    gaps = []
    states = {r["state"] for r in frames.values()}
    linked = {k for r in frames.values() if r["state"] == "measured" for k, n in r["linked"].items() if n}
    if next(iter(frames)) != "01-play" or next(reversed(frames)) != "11-restored":
        gaps.append("incomplete_editor_capture")
    if "partial" in states:
        gaps.append("overflow")
    if "unavailable" in states:
        gaps.append("unavailable_readback")
    if "disabled" in states and len(states) > 1:
        gaps.append("unexpected_disabled_frame")
    gaps.extend("missing_linked_"+k for k in ATLAS_CLASSES if k not in linked)
    for role, cls in (("owner", "headlight"), ("caster", "moving_lamp")):
        if not any(r["role"] == role and r["tile_class"] == cls for r in run["motion"]):
            gaps.append("no_moving_"+role)
    if against is None:
        gaps.append("no_shadows_off_comparison")
    else:
        off, off_setup, off_poses = atlas_run(Path(against))
        require(off_setup == setup and off["switches"] != run["switches"], "unmatched local-shadow inputs")
        require(list(poses) == list(off_poses) and poses == off_poses, "unmatched editor poses")
        require(all(off["switches"].get(k) is False for k in ("light-shadows", "headlight-shadows")),
                "comparison needs both local shadow groups off")
        require(all(f["state"] in ("disabled", "unavailable") for f in off["frames"].values()),
                "comparison retained active shadow maps")
        run["off"] = {n: dict(frame=f["frame"], revision=f["revision"], status=f["status"])
                      for n, f in off["frames"].items()}
        if any(f["status"] != "disabled" for f in off["frames"].values()):
            gaps.append("disabled_state_unconfirmed")
    state = "partial" if gaps else "observed"
    if len(states) == 1 and not linked and "measured" not in states:
        state = next(iter(states))
    return dict(state=state, gaps=gaps, **run,
                scope="Same-frame depth and map links. Motion uses vehicle identity and world position across frames. "
                      "Draw records do not identify the winning depth pixel or prove receiver visibility.")


def clip_plan(folder):
    meta = json.loads((folder / "inputs.json").read_bytes())
    args, camera = meta["args"], meta["camera"]
    requested = flag(args, "virtual-shadow-maps")
    require(args.count("--clip") == 1 and flag(args, "play-look") and requested is not None,
            "expected --play-look --clip with explicit virtual shadow switch")
    require(camera["path"] == "capture/clip.json", "missing recorded clip plan")
    raw = (folder / camera["path"]).read_bytes()
    require(digest(raw) == camera["sha256"], "clip plan digest mismatch")
    clips = json.loads(raw)
    clips = clips if isinstance(clips, list) else [clips]
    names = [spec["name"] for spec in clips]
    require(names and len(names) == len(set(names)) and all(
        n and Path(n).name == n and n not in (".", "..") for n in names), "missing or duplicate clip")
    commits = list(meta["commits"].values())
    require(len(commits) == 1 and len(commits[0]) == 40 and all(
        c in "0123456789abcdef" for c in commits[0]), "missing release revision")
    common = [arg for arg in args if arg not in ("--virtual-shadow-maps", "--no-virtual-shadow-maps")]
    common[common.index("--clip")+1] = digest(raw)
    settings = folder / "settings.json"
    return clips, requested, (commits[0], common, digest(settings.read_bytes()) if settings.is_file() else None)


def clip_sequence(spec, clip, commit, requested, *, walking=False):
    build, sequence = clip["build"], clip["sequence"]
    require(clip["mode"] == "clip" and clip["name"] == spec["name"] and clip["switches"]["play_look"] is True
            and build["profile"] == "release" and build["checkout_commit"] == commit
            and build["checkout_changed_tracked_files"] == 0
            and flag(clip["command_line"], "virtual-shadow-maps") is requested,
            "wrong clip release, route or switches")
    if walking:
        player = spec.get("player")
        require(isinstance(player, dict) and any(step.get("do") == "walk" for step in player["steps"])
                and clip["settle_at_start"]["settled"] is True, "expected a settled playable walk")
    else:
        require(not spec.get("player"), "clip check requires world-space camera keys")
    require(not any(spec.get(k) for k in ("ride", "anchor", "train_car", "player_car", "track_creature")),
            "clip check requires world-space camera keys")
    keys = [{k: p[k] for k in ("t", "eye", "look_at")} for p in spec["keys"]]
    require(len(keys) >= 2 and keys == sequence["keys"] and all(
        finite(p["t"]) and xyz(p["eye"]) and xyz(p["look_at"]) for p in keys)
        and all(a["t"] < b["t"] for a, b in zip(keys, keys[1:])), "clip camera plan mismatch")
    seconds = spec.get("seconds", keys[-1]["t"])
    rate = spec.get("fps", 10)
    require(finite(rate) and 1 <= rate <= 60 and finite(seconds) and 0.1 <= seconds <= 600,
            "invalid clip cadence")
    # clip.rs saves draw zero and every Nth draw, inclusive of the end if aligned.
    step = math.floor(60 / rate + 0.5)
    images = math.floor(seconds * 60 + 0.5) // step + 1
    if "hour_step_at_s" in spec:
        at = spec["hour_step_at_s"]
        require(finite(at) and 0 < at <= (images - 1) * step / 60 and clip.get("sun_clock") == "keyed"
                and finite(spec.get("hour_end")) and 0 <= spec["hour_end"] <= 48,
                "invalid daylight step or missing saved hold")
    require(sequence["seconds"] == seconds and sequence["sim_fps"] == 60
            and sequence["written_fps"] == 60 / step
            and len(clip["frames"]) == sequence["written_frames"] == images > 1,
            "missing clip frames or changed clock")
    require(sequence["fov_deg"] == spec.get("fov", 52) and 0 < sequence["fov_deg"] < 180
            and clip["time_of_day"] == spec.get("time_of_day", 13)
            and clip["weather"] == spec.get("weather", "clear") and finite(clip["world_time_s"])
            and clip["world_time_s"] == spec.get("world_time_s", clip["world_time_s"])
            and count(clip["width"]) and count(clip["height"]) and min(clip["width"], clip["height"]) > 0,
            "invalid clip optics, clock or weather")
    return step


def clip_camera(keys, elapsed):
    """Independent world-space key check for the native Catmull-Rom path."""
    t = min(keys[-1]["t"], keys[0]["t"] + elapsed)
    i = next((i for i in range(len(keys)-1) if keys[i+1]["t"] >= t), len(keys)-2)
    u = (t - keys[i]["t"]) / (keys[i+1]["t"] - keys[i]["t"])
    controls = [keys[max(0, min(j, len(keys)-1))] for j in range(i-1, i+3)]

    def point(field):
        # Each tangent spans the neighboring keys. Clip endpoints repeat.
        return [(2*b + (c-a)*u + (2*a-5*b+4*c-d)*(u*u) + (3*b-a-3*c+d)*(u*u*u))/2
                for a, b, c, d in zip(*(key[field] for key in controls))]

    eye = point("eye")
    dx, dy, dz = [a-b for a, b in zip(point("look_at"), eye)]
    length = math.hypot(dx, dy, dz)
    yaw = math.atan2(dx, -dz) if length else 0
    pitch = math.asin(max(-0.999, min(dy / length, 0.999))) if length else 0
    return [*eye, yaw, pitch]


def clip_frame(folder, spec, clip, row, n, tick, *, walking=False):
    path = f"{spec['name']}/{n:04}.png"
    require(row["file"] == path and count(row["frame"]) and row["frame"] == n
            and count(row["sim_frame"]) and row["sim_frame"] == tick and row["t_s"] == tick / 60,
            "wrong clip image or simulation clock")
    require(xyz(row["eye"]) and finite(row["yaw_rad"]) and finite(row["pitch_rad"]),
            "invalid clip camera")
    camera = [*row["eye"], row["yaw_rad"], row["pitch_rad"]]
    if walking:
        # These keys place the initial streaming request. The play controller
        # supplies the actual lens. Its paired recording must match exactly.
        player = row["player"]
        require(player["mode"] == "foot" and player["body"] is True and xyz(player["feet"])
                and count(player["step"]) and player["step"] <= len(spec["player"]["steps"]),
                "missing visible on-foot player")
    else:
        expected_camera = clip_camera(spec["keys"], row["t_s"])
        # Camera stores f32. The two recordings are still compared exactly.
        require(all(struct.pack("f", a) == struct.pack("f", b) or abs(a-b) < 1e-11
                    for a, b in zip(camera, expected_camera)), "camera diverged from keyed path")
    hour = clip["time_of_day"]
    mode = clip.get("sun_clock")
    if mode is not None:
        require(mode in ("keyed", "simulation", "fixed") and (mode == "keyed") == ("hour_end" in spec)
                and finite(row["sun_sim_time_s"]), "invalid sun clock source")
        if mode != "keyed":
            smooth = flag(clip["command_line"], "smooth-time")
            require(smooth is None or (mode == "simulation") == smooth, "sun clock switch mismatch")
    if "hour_end" in spec:
        if "hour_step_at_s" in spec:
            expected = hour if tick / 60 < spec["hour_step_at_s"] else spec["hour_end"]
        else:
            x = min(1, row["t_s"] / clip["sequence"]["seconds"])
            expected = hour + (spec["hour_end"] - hour) * x**3 * (x * (6*x - 15) + 10)
        hour = row["time_of_day"]
        require(finite(hour) and any(math.isclose(hour, h, rel_tol=0, abs_tol=1e-10)
                                     for h in (expected, expected % 24)), "wrong sun clock")
    elif mode is not None:
        actual = row["time_of_day"]
        expected = hour
        if mode == "simulation":
            # The simulation may have advanced during the initial scene preparation.
            first = clip["frames"][0]
            elapsed = row["sun_sim_time_s"] - first["sun_sim_time_s"]
            require(finite(first["time_of_day"]) and elapsed >= 0, "invalid simulation time")
            expected = first["time_of_day"] + elapsed / 3600
        require(finite(actual) and 0 <= actual <= 24 and
                abs(math.remainder(actual - expected, 24)) <= 1e-9, "wrong rendered sun clock")
        hour = actual
    else:
        require("time_of_day" not in row, "unexpected sun clock")
    data = (folder / path).read_bytes()
    require(data[:24] == b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sII", 13, b"IHDR", clip["width"], clip["height"])
            and data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"), "missing or incomplete clip PNG")
    return dict(sim_frame=tick, file=path, sha256=digest(data), time_of_day=hour,
                camera=camera, lens=row.get("lens"))


def clip_pages(vsm, requested, previous, first, frame, gaps):
    result = page_window(vsm, requested, "interval")
    total, old = vsm.get("totals"), previous.get("totals")
    if previous:
        require(previous["allocated"] is vsm["allocated"], "VSM allocation changed mid-clip")
    if not vsm["allocated"]:
        require(total is None, "unallocated VSM retained counters")
        if requested or result["fallback"] != "disabled":
            gaps.add("unavailable" if requested else "disabled_state_unconfirmed")
        return result

    delta, end = vsm["interval"], frame["sim_frame"]
    require(count(delta["first_sim_frame"]) and count(delta["last_sim_frame"])
            and delta["first_sim_frame"] == first and delta["last_sim_frame"] == end
            and delta["plans"] <= end-first+1, "overlapping or incomplete VSM interval")
    result["window"].update(first_sim_frame=first, last_sim_frame=end,
                            held_before=delta["held_before"], held_after=delta["held_after"])
    depth, samples = delta["depth_samples"], total["depth_samples"]
    require(all(count(depth[k]) and count(samples[k]) and depth[k] <= samples[k] for k in SAMPLE_COUNTS)
            and (delta["receipts"] or not any(depth[k] for k in SAMPLE_COUNTS)),
            "invalid clip depth feedback")
    if old is not None:
        require(all(total[k] - old[k] == delta[k] for k in PAGE_COUNTS)
                and all(samples[k] - old["depth_samples"][k] == depth[k] for k in SAMPLE_COUNTS)
                and old["depth_samples"]["stride"] == depth["stride"]
                and old["held"] == delta["held_before"], "non-monotone or inconsistent VSM counters")
    if delta["plans"] < end-first+1:
        gaps.add("draws_without_page_plan")
    if not vsm["active"]:
        gaps.add("inactive_draw")
    if result["fallback"]:
        gaps.add("fallback")
    overflow = vsm["last_overflow_pages"] if vsm["active"] else vsm.get("last_overflow_pages", 0)
    require(count(vsm["capacity"]) and 0 < vsm["capacity"] <= 32 and count(overflow)
            and overflow <= vsm["capacity"], "invalid overflow count")
    receipt = vsm.get("overflow_receipt")
    if receipt is not None:
        require(count(receipt["mask"]) and receipt["mask"] < 1 << vsm["capacity"]
                and bin(receipt["mask"]).count("1") == overflow, "invalid overflow feedback")
    result["last_overflow_pages"] = overflow
    if depth["overflow"] or overflow:
        gaps.add("overflow")
    if vsm["active"]:
        table_key = "clipmap_table" if vsm["layout"] == "clipmap" else "c0_table"
        table = vsm.get(table_key)
        require(isinstance(table, dict) and table["eye"] == frame["camera"][:3]
                and count(table["serial"]) and table["serial"] > 0, "absent or stale active VSM table")
        prev = previous.get(table_key)
        if prev is not None:
            require(prev["owner"] == table["owner"] and prev["serial"] < table["serial"],
                    "stale VSM table serial")
        slots = table["cell_slots"]
        require(len(slots) == vsm["mapped"] == len({s for _, s in slots}) == len({c for c, _ in slots})
                and all(count(c) and count(s) and s < vsm["capacity"] for c, s in slots),
                "missing or aliased VSM pages")
        result.update(table_serial=table["serial"], requested_last=vsm["requested"])
        if table.get("overflow_mask"):
            gaps.add("overflow")
    return result


def clip_run(folder, spec, commit, requested):
    clip = json.loads((folder / (spec["name"]+".json")).read_bytes())
    step = clip_sequence(spec, clip, commit, requested)
    frames, gaps, previous = [], set(), {}
    for n, row in enumerate(clip["frames"]):
        try:
            frame = clip_frame(folder, spec, clip, row, n, n * step)
            vsm = row["virtual_shadow_maps"]
            frame["vsm"] = clip_pages(vsm, requested, previous, (n-1)*step+1 if n else 0, frame, gaps)
            previous = vsm
            frames.append(frame)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{spec['name']} image {n}: {exc}") from exc
    totals = None
    if previous["allocated"]:
        # Sum intervals only. The lifetime totals include warmup and earlier clips.
        records = [f["vsm"] for f in frames]
        totals = {k: sum(r["window"][k] for r in records) for k in PAGE_COUNTS}
        totals["depth_samples"] = {k: sum(r["returned_depth_samples"][k] for r in records)
                                   for k in SAMPLE_COUNTS}
        totals["depth_samples"]["stride"] = records[0]["returned_depth_samples"]["stride"]
        if not totals["mapped"]:
            gaps.add("no_mapped_pages")
        if not totals["depth_samples"]["mapped"]:
            gaps.add("no_mapped_depth_samples")
    moving = any(f["camera"] != frames[0]["camera"] for f in frames)
    sun_change = any(f["time_of_day"] != frames[0]["time_of_day"] for f in frames)
    if requested and not (moving or sun_change):
        gaps.add("no_camera_or_sun_motion")
    context = {k: clip.get(k) for k in ("width", "height", "weather", "day_of_year", "sky_state_input",
                                         "world_time_s", "rail_time_s", "time_of_day", "sun_clock")}
    return dict(context=context, moving=moving, sun_change=sun_change, totals=totals,
                frames=frames, gaps=sorted(gaps))


def verify_clip(folder, against=None):
    specs, requested, inputs = clip_plan(Path(folder))
    require(requested, "expected enabled VSM clip first")
    clips, gaps = {}, set()
    if against is None:
        gaps.add("no_shadows_off_comparison")
    else:
        _, off_request, off_inputs = clip_plan(Path(against))
        require(not off_request and off_inputs == inputs, "unmatched clip inputs or missing explicit off")
    for spec in specs:
        run = clip_run(Path(folder), spec, inputs[0], True)
        clips[spec["name"]] = run
        gaps.update(run["gaps"])
        if against is not None:
            off = clip_run(Path(against), spec, inputs[0], False)
            require(run["context"] == off["context"], "unmatched clip environment")
            gaps.update(off["gaps"])
            for on_row, off_row in zip(run["frames"], off["frames"]):
                require(all(on_row[k] == off_row[k] for k in ("sim_frame", "file", "time_of_day", "camera", "lens")),
                        f"unmatched camera or clock at {on_row['file']}")
                on_row.update(off=off_row["vsm"], off_sha256=off_row["sha256"])
    if not any(run["moving"] for run in clips.values()):
        gaps.add("no_camera_motion")
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), clips=clips, commit=inputs[0],
                scope="Recorded images and page changes through the last saved draw. Depth samples are "
                      "feedback received in each interval and can refer to earlier draws. "
                      "Matching camera and clock do not establish visual quality.")



def motion_sources(d, gaps):
    n = d["attempted"]
    require(count(n) and d["capacity"] == 1024, "invalid DI list limits")
    if n > 1024:
        gaps.add("source_overflow")
    n = min(n, 1024)
    ranks, seen, prior = {}, set(), None
    for key, source in sorted(d["sources"].items(), key=lambda item: int(item[0])):
        rank, raw, words = int(key), source["raw"], source["words"]
        require(str(rank) == key and 0 <= rank < n and count(raw) and raw < n and raw not in seen
                and len(words) == 16 and all(count(w) and w < 2**32 for w in words)
                and type(source["matches_previous"]) is bool, "invalid sampled rank or slot")
        order = (*words[:15], raw)
        require(prior is None or prior < order, "rank order disagrees with sampled light records")
        prior = order
        seen.add(raw)
        floats = struct.unpack("<16f", struct.pack("<16I", *words))
        require(all(map(finite, floats[:13]+floats[14:])) and floats[3] > 0 and floats[7] > 0,
                "unsupported sampled lamp")
        # Atlas slots may change, but a floor cutoff is part of lamp identity.
        ranks[rank] = (*words[:15], words[15] if floats[15] < -500 else 1)
    return ranks


def motion_hold(tag, ranks):
    bits, = struct.unpack("<H", struct.pack("<e", tag))
    hold = ((bits >> 10) & 31) - 15
    require((bits & 1023) == ranks[0] and bool(bits & 32768) == (len(ranks) > 1)
            and 0 <= hold <= 9, "shadow owner or mover hold disagrees with selected rank")
    return hold


def motion_tap(d, tap, sources, gaps):
    require("mover_encoding" not in tap, "DI mover encoding belongs to the frame")
    ranks, free, raw, result = (tap[k] for k in ("ranks", "free", "raw", "resolved"))
    require(xyz(free) and min(free) >= 0 and bool(ranks) == (max(free) > 0)
            and len(ranks) <= (4 if d["top"] else 2) and len(set(ranks)) == len(ranks)
            and all(count(k) and k in sources for k in ranks), "invalid DI support")
    fields = ["surface", "raw", "resolved"] + (["carried", "kept"] if d["history"] else [])
    require(all(len(tap[k]) == 4 and all(map(finite, tap[k])) for k in fields)
            and min(raw[:3]+result[:3]) >= 0 and (not ranks or tap["surface"][3] >= 0),
            "invalid DI texel")
    # The shader stores a normalized surface or its explicit invalid-pixel
    # sentinel. A copied half-float row can be finite in a float32 field.
    x, y, z, depth = tap["surface"]
    require((depth >= 0 and math.isclose(x*x+y*y+z*z, 1., rel_tol=1e-4))
            or (not ranks and tap["surface"] == [0, 1, 0, -1]), "invalid DI receiver surface")
    def luma(v):
        return sum(a*b for a, b in zip(LW, v))
    sample = dict(surface=tap["surface"], cell=tap["cell"], ranks=ranks, lamps=[sources[r] for r in ranks],
                  free=free, output=luma(result), supported=bool(ranks))
    if not d["history"]:
        # A blocked lamp still has support. Only the empty sentinel
        # forbids RGB in both the raw and bilateral output.
        require("kept" not in tap and "carried" not in tap and raw[3] == (-2 if ranks else -1)
                and (ranks or not any(raw[:3] + result[:3])), "invalid fresh reference support")
        return dict(sample, current=luma(raw))
    carried, kept = tap["carried"], tap["kept"]
    if not ranks:
        require(not any(carried + kept + raw + result[:3]), "history or light without support")
        return dict(sample, current=0, age=0, carry=0, moved=False)
    old = motion_hold(carried[3], ranks)
    cap = 64 if d["top"] else 16
    require(all(0 <= x <= 1 for x in carried[:2]) and 0 <= carried[2] <= cap, "invalid carried share")
    if not d["history_input"] or not all(d["sources"][str(r)]["matches_previous"] for r in ranks):
        require(not any(carried[:3]) and old == 0, "history crossed a cut or changed source")
    moved, share = mover_share(raw[3], mover_encoding(d, True))
    if not any(raw[:3]):
        require(not any(kept + result[:3]), "stale history under incident precision floor")
        gaps.add("incident_underflow")
        return dict(sample, current=0, age=0, carry=carried[2], moved=False)
    hold = motion_hold(kept[3], ranks)
    require(0 <= share <= 1 and all(0 <= x <= 1 for x in kept[:2]) and 1 <= kept[2] <= cap
            and hold in (max(0, old-1), 9) and (not moved or hold == 9)
            and (not hold or kept[2] == 1), "invalid shadow history or mover lifetime")
    if carried[2] == 0 or hold:
        require(kept[2] == 1 and kept[:2] == [share, share], "reset inherited age or stale shadow share")
    return dict(sample, current=luma(raw)*share, age=kept[2], carry=carried[2], moved=moved,
                filtered_share=kept[0], current_share=share)


def motion_frame(row, size, history, previous, step, gaps, uv=UV):
    samples, route = row["light_samples"], row["restir_receivers"]
    d = samples["di_clip"]
    serial = samples["frame"]
    # Coordinates are read as f32 by the renderer. Verify each point in
    # order, including the 32-point grid in native editor captures.
    expected = [[struct.unpack("f", struct.pack("f", x))[0] for x in pair] for pair in uv]
    require(count(serial) and d["frame"] == serial and 1 <= len(uv) <= 32
            and len(samples["uv"]) == len(uv)
            and all(len(got) == len(pair) == 2 and all(
                finite(x) and 0 <= x <= 1 and x in (v, f)
                for x, v, f in zip(got, pair, cell))
                for got, pair, cell in zip(samples["uv"], uv, expected)), "wrong DI clip serial or UV")
    if previous:
        require(serial == previous["serial"] + step, "stale sampled frame")
    prior_encoding = previous.get("mover_encoding") if previous else None
    if d["state"] == "unavailable":
        require(d["reason"] and "taps" not in d, "unavailable clip contains DI data")
        gaps.add("unavailable_"+d["reason"])
        return dict(serial=serial, taps=[], mover_encoding=prior_encoding)
    encoding = mover_encoding(d, history)
    require(prior_encoding is None or prior_encoding == encoding, "mixed DI mover encodings")
    half = [max(1, k//2) for k in size]
    require(d["state"] == "measured" and route["active"] is True and route["fallback_reason"] is None
            and route["path"] == "split_direct" and route["ordered"] is True and route["fresh_pick"] is True
            and route["final_visibility"] is True and d["history"] is route["shadow_history"] is history
            and type(d["history_input"]) is bool and d["history_input"] is route["shadow_history_input"]
            and (history or not d["history_input"]) and type(d["top"]) is bool and d["top"] is route["top_shadows"]
            and type(d["merged"]) is bool and d["merged"] == (route["source_list"] == "merged_dynamic")
            and route["active_size"] == route["allocation_size"] == size and d["size"] == half + size
            and count(d["dispatch"]) and d["dispatch"] == route["dispatch"] and d["parity"] in (0, 1),
            "DI clip route, size or dispatch mismatch")
    if previous and previous["taps"]:
        require(d["dispatch"] == (previous["dispatch"] + step) % 2**32
                and d["parity"] == (previous["parity"] + step) % 2, "stale DI dispatch or bank")
    sources = motion_sources(d, gaps)
    if previous and step == 1 and previous["taps"]:
        prior = previous["sources"]
        for rank in sources.keys() & prior.keys():
            if d["sources"][str(rank)]["matches_previous"]:
                require(sources[rank] == prior[rank], "changed lamp marked as a valid predecessor")
    layer = samples["layers"]["restir_diffuse"]
    require(layer["size"] == half and len(layer["patches"]) == len(d["taps"]) == len(uv), "missing DI probes")
    taps, used = [], set()
    for point, tap, patch in zip(uv, d["taps"], layer["patches"]):
        # The original layer addresses its own UV independently. Match it
        # only if that rounds to the same cell as the compositor's floor.
        xy = [min(p//2, k-1) for p, k in zip(address(point, size), half)]
        require(tap["cell"] == xy and patch["pixel"] == address(point, half)
                and (patch["pixel"] != xy or patch["rgba"] == tap["resolved"]), "wrong DI cell or stale result")
        taps.append(motion_tap(d, tap, sources, gaps))
        used.update(tap["ranks"])
    require(used == set(sources), "unused rank evidence")
    return dict(serial=serial, dispatch=d["dispatch"], parity=d["parity"], taps=taps, sources=sources,
                mover_encoding=encoding)


def motion_run(folder, spec, commit, vsm, history, gaps):
    clip = json.loads((folder / (spec["name"]+".json")).read_bytes())
    step = clip_sequence(spec, clip, commit, vsm)
    require(flag(clip["command_line"], "lamp-shadow-history") is history, "wrong clip history switch")
    if step != 1:
        gaps.add("unsampled_draws")
    frames, previous = [], None
    for n, row in enumerate(clip["frames"]):
        try:
            frame = clip_frame(folder, spec, clip, row, n, n*step)
            current = motion_frame(row, [clip["width"], clip["height"]], history, previous, step, gaps)
            frames.append((frame, current))
            previous = current
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{spec['name']} DI image {n}: {exc}") from exc
    context = [clip.get(k) for k in ("width", "height", "weather", "day_of_year", "sky_state_input",
                                     "world_time_s", "rail_time_s", "time_of_day")]
    return frames, context


def error_stats(values):
    if not values:
        return None
    return dict(count=len(values), mean_signed=sum(values)/len(values),
                mean_absolute=sum(map(abs, values))/len(values), peak_absolute=max(map(abs, values)))


def motion_errors(current, delta, bilateral):
    return dict(current_vs_raw=error_stats(current), resolved_vs_raw=error_stats(delta),
                resolved_vs_bilateral=error_stats(bilateral))


def motion_metrics(rows, reference, gaps):
    totals = dict(measured=0, supported=0, carried=0, mover_hits=0, zero_share=0, arrivals=0, losses=0,
                  lead_changes=0, changed_inputs=0, matched=0, positive=0)
    current, bilateral, delta, steps = [], [], [], []
    previous = {}
    for n, (frame, data) in enumerate(rows):
        if reference:
            other, control = reference[n]
            require(all(frame[k] == other[k] for k in ("sim_frame", "file", "time_of_day", "camera", "lens")),
                    f"unmatched DI camera or clock at {frame['file']}")
        for i, tap in enumerate(data["taps"]):
            totals["measured"] += 1
            totals["supported"] += int(tap["supported"])
            totals["carried"] += int(tap["carry"] > 0)
            totals["mover_hits"] += int(tap["moved"])
            totals["zero_share"] += int(tap.get("current_share") == 0)
            totals["positive"] += int(tap["current"] > 0)
            if n and rows[n-1][1]["taps"] and rows[n-1][0]["sim_frame"] + 1 == frame["sim_frame"]:
                prior = rows[n-1][1]["taps"][i]
                totals["arrivals"] += int(tap["supported"] and not prior["supported"])
                totals["losses"] += int(prior["supported"] and not tap["supported"])
                totals["lead_changes"] += int(bool(tap["lamps"] and prior["lamps"])
                                               and tap["lamps"][0] != prior["lamps"][0])
            if not reference or not control["taps"]:
                continue
            other_tap = control["taps"][i]
            if not tap["supported"]:
                totals["changed_inputs"] += int(other_tap["supported"])
                continue
            # Seed and exact sampled light records matter even at matched
            # cameras. Streaming or a different traffic feed can alter them.
            if data["dispatch"] != control["dispatch"] or any(
                    tap[k] != other_tap[k] for k in ("surface", "free", "lamps", "cell")):
                totals["changed_inputs"] += 1
                continue
            totals["matched"] += 1
            current.append(tap["current"] - other_tap["current"])
            bilateral.append(tap["output"] - other_tap["output"])
            error = tap["output"] - other_tap["current"]
            delta.append(error)
            if i in previous and previous[i][0]+1 == frame["sim_frame"]:
                steps.append(error - previous[i][1])
            previous[i] = frame["sim_frame"], error
    if not any(frame["camera"] != rows[0][0]["camera"] for frame, _ in rows):
        gaps.add("no_camera_motion")
    for key in ("positive", "carried", "matched", "arrivals", "losses", "lead_changes"):
        if not totals[key]:
            gaps.add("no_"+key)
    if totals["changed_inputs"]:
        gaps.add("unmatched_inputs")
    if not steps:
        gaps.add("no_matched_adjacent_support")
    return dict(counts=totals, **motion_errors(current, delta, bilateral), adjacent_error_change=error_stats(steps))


def verify_motion(folder, against=None):
    def plan_for(path, history):
        specs, vsm, (commit, args, settings) = clip_plan(Path(path))
        require(flag(args, "lamp-shadow-history") is history and all(flag(args, k) is True for k in
                ("restir-di", "lamp-pick-fresh", "light-samples", "scene-light-capture")),
                "expected explicit sampled DI history contrast")
        return specs, vsm, commit, [a for a in args if a not in ("--lamp-shadow-history", "--no-lamp-shadow-history")], settings
    plan = plan_for(folder, True)
    if against:
        require(plan == plan_for(against, False), "unmatched DI clip release or settings")
    specs, vsm, commit, _, _ = plan
    clips, gaps = {}, set()
    if not against:
        gaps.add("no_history_off_reference")
    for spec in specs:
        rows, context = motion_run(Path(folder), spec, commit, vsm, True, gaps)
        reference = None
        if against:
            reference, other = motion_run(Path(against), spec, commit, vsm, False, gaps)
            require(context == other and len(rows) == len(reference), "unmatched DI environment")
        clips[spec["name"]] = motion_metrics(rows, reference, gaps)
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), commit=commit, clips=clips,
                scope="Sparse screen-space samples before material response. Units are linear DI irradiance Y. "
                      "The off route provides fresh raw and bilateral references. Fixed UVs do not track objects. "
                      "A changed selected payload is not proof of motion by a persistent lamp. No visual verdict.")


LAMP_RECEIVERS = ("fog", "people", "hero_skin", "strands")


def lamp_actor_match(stage, actor):
    """Every visit must come from the actor index claimed in this submission."""
    index = actor.get("agent_index")
    lo, hi = stage.get("agent_index_min"), stage.get("agent_index_max")
    return count(index) and index < 2**32 - 1 and count(lo) and count(hi) and lo == hi == index


def lamp_stages(row, lamp, person, actor):
    """Authenticate proof-only counters from the same GPU copy as the DI taps."""
    samples = row["light_samples"]
    record = samples.get("lamp_receivers")
    if record is None:
        return dict(state="unavailable", reason="not_recorded")
    require(count(record["frame"]) and record["frame"] == samples["frame"], "Stale lamp receiver frame")
    if record["state"] == "unavailable":
        require(record["reason"] and "receivers" not in record, "Unexpected unavailable lamp counters")
        return record

    def pinned(got, expected):
        if expected is None:
            return got is None
        fmt = "<" + str(len(expected)) + "f"
        return (isinstance(got, list) and len(got) == len(expected) and all(map(finite, got))
                and struct.pack(fmt, *got) == struct.pack(fmt, *expected))

    point = lamp["position"] + [lamp["range"]] if lamp and lamp["candela"] else None
    feet = person["position"] if person else None
    require(record["state"] == "recorded" and count(record["change"]) and record["change"] == row["change"]
            and pinned(record["feet"], feet) and pinned(record["point_range"], point)
            and set(record["receivers"]) == set(LAMP_RECEIVERS), "Stale receiver, source or edit")
    seen = 0
    for key, obs in record["receivers"].items():
        visits, outside, blocked, admitted, positive = [
            obs[k] for k in ("visits", "outside", "blocked", "admitted", "positive")]
        peak = obs["peak_rgb"]
        require(all(count(n) and n < 2**32 for n in (visits, outside, blocked, admitted, positive))
                and finite(peak) and peak >= 0 and (peak > 0) == (positive > 0)
                and positive <= admitted and outside + blocked + admitted <= visits
                and (feet or not visits) and (point or not (outside + blocked + admitted)),
                f"Inconsistent {key} lamp measurements")
        if key in ("hero_skin", "strands") and actor[key] and visits:
            require(lamp_actor_match(obs, actor), f"Missing, mixed or wrong {key} actor index")
        if not visits or key not in ("hero_skin", "strands"):
            require(obs.get("agent_index_min") is None and obs.get("agent_index_max") is None,
                    f"Unexpected {key} actor index")
        seen += outside + blocked + admitted
        if key == "fog" and admitted + blocked:
            fog = row["restir_receivers"]["fog"]
            require(fog["owner"] == "atmosphere" and fog["active"] is True and fog["fallback_reason"] is None,
                    "Received light without active local fog")
        state = ("no_receiver_target" if not feet else "no_receiver_evaluation" if not visits
                 else "no_staged_lamp" if not point else "positive" if positive
                 else "admitted_dark" if admitted else "blocked" if blocked
                 else "no_sealed_room" if outside else "lamp_not_evaluated")
        require(obs["state"] == state, f"Wrong {key} lamp response")
    slot = record["source_slot"]
    require((count(slot) and slot < 2**32 - 1) if seen else slot is None, "Missing or stale lamp source slot")
    return record


def lamp_actor(row, person, capability):
    """Match the requested placement to the actor claimed in this native submission."""
    target = row.get("target_pose")
    if not person or not person.get("live_pose"):
        require(target is None, "Unexpected or retired live actor")
        return dict(state="ordinary" if person else "restored", hero_skin=False, strands=False)
    require(isinstance(target, dict) and isinstance(capability, dict)
            and count(capability.get("model")) and type(capability.get("live_pose")) is bool
            and type(capability.get("strand_groom")) is bool, "Missing live actor evidence")
    model = capability["model"]
    require(person["asset"].startswith(f"person/{model}-"), "Stale actor asset registration")
    if target.get("state") == "ordinary":
        require(target.get("reason") and target.get("draw") is None, "Inconsistent fallback actor")
        return dict(state="ordinary", reason=target["reason"], hero_skin=False, strands=False)

    def same_xyz(left, right):
        return xyz(left) and xyz(right) and struct.pack("<3f", *left) == struct.pack("<3f", *right)

    index, draw = target["agent_index"], target["draw"]
    require(target["state"] == "live" and target["reason"] is None and capability["live_pose"]
            and count(target["model"]) and target["model"] == model and count(index)
            and count(target["feed"]) and target["feed"] > 0 and type(target["strand_renderer"]) is bool
            and same_xyz(target["position"], person["position"]) and finite(target["phase"])
            and struct.pack("<f", target["phase"]) == struct.pack("<f", person["phase"]),
            "Live actor placement or phase mismatch")
    if draw is None:
        return dict(state="live", reason="no_portrait_draw", hero_skin=False, strands=False)
    pos, mesh = draw["position_scale"], draw["mesh_slice"]
    require(count(draw["model"]) and draw["model"] == model and count(draw["agent_index"])
            and draw["agent_index"] == index and isinstance(mesh, list) and len(mesh) == 4
            and all(map(count, mesh)) and mesh[1] and mesh[3] == index
            and isinstance(pos, list) and len(pos) == 4 and same_xyz(pos[:3], person["position"])
            and finite(pos[3]) and pos[3] == 1 and count(draw["slot"]) and count(draw["pose_slot"])
            and count(draw["scheduled_strands"]), "Stale live pose, mesh or agent claim")
    encoded = draw["encoded"]
    skin = (draw["complete_pose"] is True and draw["joints"] == 55 and draw["body_in_frustum"] is True
            and draw["head_in_frustum"] is True and encoded["morph_skin"] is True
            and count(encoded["skin_cloth_indices"]) and encoded["skin_cloth_indices"] > 0)
    strands = (skin and target["strand_renderer"] and capability["strand_groom"]
               and draw["reduced_live_mesh"] is False and draw["scheduled_strands"] > 0
               and encoded["measured_scalp"] is True)
    return dict(state="live", hero_skin=skin, strands=strands, model=model, feed=target["feed"],
                agent_index=index, slot=draw["slot"], scheduled_strands=draw["scheduled_strands"],
                pose_status=draw["pose_status"], head_distance_m=draw["head_distance_m"])


def lamp_comparison(frames):
    """A changed actor, mixed gates or missing sample cannot prove the wall control."""
    groups = {}
    for frame in frames:
        lamp = frame["lamp"]
        if frame["same_pose"] and lamp and lamp["candela"]:
            groups.setdefault(tuple(lamp["position"]), []).append(frame)
    result = {}
    for lane in LAMP_RECEIVERS:
        response = []
        for point, rows in groups.items():
            def observed(r):
                actor = r["actor"]
                stage = r["stages"].get("receivers", {}).get(lane)
                if lane in ("hero_skin", "strands") and (
                        not actor[lane] or not stage or not lamp_actor_match(stage, actor)):
                    return None
                if lane == "people" and actor["state"] != "ordinary":
                    return None
                return stage

            hits = [observed(r) for r in rows]
            if all(h and h["positive"] and not h["outside"] and not h["blocked"] for h in hits):
                state = "positive"
            elif all(h and h["blocked"] and not h["outside"] and not h["admitted"] for h in hits):
                state = "blocked"
            else:
                state = "inconclusive"
            response.append(dict(position=point, state=state, steps=[r["step"] for r in rows]))
        states = {p["state"] for p in response}
        result[lane] = dict(positive_and_blocked={"positive", "blocked"} <= states, positions=response)
    return result


class LampRun(NamedTuple):
    report: dict
    inputs: dict
    run: dict
    samples: list


def lamp_run(folder):
    """Recheck staged light, actor and native frame before comparing sampled cells."""
    from . import editor_proof, lamp_series, lumen_receipts
    root = Path(folder)
    inputs = json.loads((root / "inputs.json").read_bytes())
    run = json.loads((root / "lamp-series.json").read_bytes())
    grid = lumen_receipts.clip_grid(root, inputs)
    args, commits = inputs["args"], list(inputs["commits"].values())
    history = flag(args, "lamp-shadow-history")
    require(grid and inputs["editor_check"] is True and "--play" in args
            and all(flag(args, k) for k in ("devlogs", "scene-light-capture", "light-samples",
                    "restir-di", "restir-ordered-proposals", "restir-final-visibility",
                    "restir-split-direct", "lamp-pick-fresh")) and history is run["history"] and history is not None
            and len(commits) == 1 and len(commits[0]) == 40 and all(c in "0123456789abcdef" for c in commits[0]),
            "Missing native lamp series inputs")
    plan = inputs["lamp_series"]
    lamp_series.validate(plan)
    plan = lamp_series.resolve_height(plan, run["floor_y_m"])
    key, actor, asset = "light." + plan["id"], run["actor"], run["asset"]
    rows, edits, events = run["frames"], run["edits"], run["events"]
    require(lamp_series.same_values(plan, run["resolved_plan"]) and lamp_series.person(asset)
            and plan.get("asset", asset) == asset and run["lamp"] == key and run["receiver"] == lamp_series.RECEIVER
            and isinstance(actor, str) and actor and len(rows) == len(edits) == len(events) == len(plan["steps"]),
            "Staged lamp plan, person or history mismatch")
    editor_proof.check_events(edits, dict(gap=False, events=events))
    baseline = rows[0]
    player, camera = baseline["player"], baseline["camera"]
    require(player["first_person"] is True and xyz(player["feet"]) and player["feet"][1] == run["floor_y_m"]
            and xyz(camera["eye_m"]) and xyz(camera["forward"]) and finite(camera["fov_y_deg"]),
            "Expected a fixed first-person camera")
    session = baseline["revision"].rsplit("-", 1)[0]
    values = {k: v for k, v in baseline["values"].items() if k != lamp_series.RECEIVER}
    require(key not in values, "Lamp present before first edit")
    gaps, captures, samples = set(), [], []
    previous = None
    for i, (action, patch) in enumerate(lamp_series.patches(plan, asset, key)):
        row, edit = rows[i], edits[i]
        change = row["change"]
        require(count(change) and (not i or change > rows[i-1]["change"]) and change == edit["change"]
                and edit["actor"] == actor and lamp_series.same_values(edit["applied"], patch)
                and edit["revision"] == f"{session}-{change}" and row["action"] == action
                and row["camera"] == camera and row["player"] == player and row["viewport"] == lamp_series.SIZE
                and count(edit["presented_frame"]) and edit["presented_frame"] < row["presented_frame"]
                and (not i or edit["presented_frame"] > rows[i-1]["presented_frame"]),
                "Unmatched lamp camera, pose, edit or frame")
        editor_proof.presented(row, edit["revision"])
        for field, value in patch.items():
            if value is None:
                del values[field]
            else:
                values[field] = value
        require(lamp_series.same_values(row["values"], values), "Stale lamp or person state")
        name = f"{i:02d}-{action}.png"
        data = (root / name).read_bytes()
        require(row["file"] == name and row["sha256"] == digest(data)
                and data[:24] == b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", *lamp_series.SIZE),
                "Changed lamp viewport")
        serial = row["light_samples"]["frame"]
        step = serial - previous["serial"] if previous else 1
        require(count(serial) and serial > 0 and step > 0 and row["light_samples"]["di_clip"]["state"] == "measured",
                "Missing current light sample")
        previous = motion_frame(row, lamp_series.SIZE, history, previous, step, gaps, uv=grid)
        samples.append(previous)
        sample = dict(action=action, light_samples=row["light_samples"])
        lamp_series.lamp_support(sample, plan, i, gaps)
        require(all(row[k] == sample[k] for k in ("lamp_position", "sampled_ranks_at_position",
                "sampled_ranks_at_prior_positions")), "Stale lamp support")
        ranks = sample["sampled_ranks_at_position"]
        same_pose = values.get(lamp_series.RECEIVER) == baseline["values"][lamp_series.RECEIVER]
        if not i:
            before = previous["taps"]
        cells = []
        if same_pose and len(ranks) == 1:
            for current, old, tap in zip(previous["taps"], before, row["light_samples"]["di_clip"]["taps"]):
                if ranks[0] in tap["ranks"] and current["surface"] == old["surface"]:
                    cells.append(dict(cell=current["cell"], sources=len(tap["ranks"]),
                                      raw_y=current["current"], baseline_y=old["current"]))
        receiver_actor = lamp_actor(row, values.get(lamp_series.RECEIVER), run.get("asset_details"))
        captures.append(dict(step=i, action=action, frame=row["presented_frame"], serial=serial,
                             same_pose=same_pose, lamp=values.get(key), sampled_ranks=ranks,
                             same_surface_cells=cells,
                             actor=receiver_actor,
                             stages=lamp_stages(row, values.get(key), values.get(lamp_series.RECEIVER), receiver_actor)))
    require(sorted(gaps) == run["gaps"], "Lamp evidence gaps differ")
    report = dict(commit=commits[0], asset=asset, camera=camera, frames=captures, gaps=sorted(gaps),
                  comparison=lamp_comparison(captures),
                  scope="Raw DI can include other lamps. Receiver counts cover shader evaluations near the staged "
                        "feet before blending. Skin and strand comparisons require one matching agent index per draw. "
                        "Fog and ordinary people remain spatial. Winning pixels and physical door state are unverified.")
    return LampRun(report, inputs, run, samples)


def lamp_pair_plan(folder, data, history):
    report, inputs, run, _ = data
    args = inputs["args"]
    switches = ("--lamp-shadow-history", "--no-lamp-shadow-history")
    other = [a for a in args if a not in switches]
    require(run["history"] is history and len(other) == len(args) - 1,
            "Expected one explicit history-on switch and a history-off reference")
    # An external settings layer is not copied for editor proofs.
    require(flag(args, "smooth-time") is False and "--settings-layer" not in args,
            "Lamp comparison needs fixed time and pinned settings")
    settings = Path(folder) / "settings.json"
    return (dict(inputs, commits=report["commit"], args=other),
            digest(settings.read_bytes()) if settings.is_file() else None,
            report["camera"], report["asset"], run["asset_details"], run["frames"][0]["player"])


def lamp_pair_step(index, history, reference, previous_cells, gaps):
    left, _, run, samples = history
    right, _, control, controls = reference
    frame, other = left["frames"][index], right["frames"][index]
    row, ref = run["frames"][index], control["frames"][index]
    di, fresh = samples[index], controls[index]
    action = frame["action"]
    name = f"{index:02d}-{action}"
    # Agent and draw slots are local to a submission. Each was checked
    # against its own feed in lamp_actor. Match the asset, pose and path.
    require(row["values"] == ref["values"] and all(frame["actor"].get(k) == other["actor"].get(k)
            for k in ("state", "model", "reason", "pose_status", "hero_skin", "strands")),
            f"{name} unmatched staged actor or scene")
    route, baseline = row["restir_receivers"], ref["restir_receivers"]
    require(route["history_validation"] == "fresh_shadow_share" and baseline["history_validation"] == "fresh_only"
            and route["source_list"] in ("sky_frame", "merged_dynamic")
            and all(route.get(k) == baseline.get(k) for k in ("source_list", "top_shadows", "tube_shadows",
                    "opaque", "people", "fog", "hair", "sources_suppressed", "sky_lights_enabled")),
            f"{name} unmatched DI receiver routes")
    active = action in ("on", "move")
    lane = "hero_skin" if history.inputs["lamp_series"].get("live_pose") else "people"
    if any(f["stages"]["state"] != "recorded" for f in (frame, other)):
        gaps.add(name + "_missing_receivers")
    elif active and any(not f["stages"]["receivers"][lane]["visits"] for f in (frame, other)):
        gaps.add(name + "_no_actor_evaluation")
    elif any(frame["stages"]["receivers"][k]["state"] != other["stages"]["receivers"][k]["state"]
             for k in LAMP_RECEIVERS):
        gaps.add(name + "_receiver_response_changed")

    # An edit has already been presented by the time the native image
    # request arrives. A new lamp may have legitimate intervening history.
    elapsed = di["serial"] - samples[index - 1]["serial"] if index else None
    clocks = (di["dispatch"] == fresh["dispatch"] and di["parity"] == fresh["parity"]
              and frame["frame"] - run["edits"][index]["presented_frame"]
              == other["frame"] - control["edits"][index]["presented_frame"])
    if not clocks:
        gaps.add(name + "_unmatched_dispatch_or_edit_interval")
    ranks, selected = frame["sampled_ranks"], other["sampled_ranks"]
    changed = active and (action == "on" or struct.pack("<3f", *frame["lamp"]["position"])
                          != struct.pack("<3f", *left["frames"][index-1]["lamp"]["position"]))
    cells = {}
    counts = dict(matched=0, changed_inputs=0, carried=0, retained=0, positive=0, mover_hits=0,
                  cleared=0, other_support=0)
    current, delta, bilateral = [], [], []
    for i, (tap, raw) in enumerate(zip(di["taps"], fresh["taps"])):
        if active:
            staged = len(ranks) == 1 and ranks[0] in tap["ranks"]
            counterpart = len(selected) == 1 and selected[0] in raw["ranks"]
            if not staged and not counterpart:
                continue
            if staged and changed:
                require(tap["carry"] <= elapsed - 1 and tap["age"] <= elapsed,
                        f"{name} history predates staged lamp change")
            valid = staged and counterpart
        else:
            if i not in previous_cells:
                continue
            valid = (tap["surface"] == previous_cells[i] and not ranks and not other["sampled_ranks"]
                     and not row["sampled_ranks_at_prior_positions"] and not ref["sampled_ranks_at_prior_positions"])
        if not clocks or not valid or any(tap[k] != raw[k] for k in ("cell", "surface", "ranks", "lamps", "free")):
            counts["changed_inputs"] += 1
            continue
        counts["matched"] += 1
        if active:
            cells[i] = tap["surface"]
            counts["carried"] += int(tap["carry"] > 0)
            counts["retained"] += int(tap["age"] > 1)
            counts["positive"] += int(tap["current"] > 0 and raw["current"] > 0)
            counts["mover_hits"] += int(tap["moved"])
        elif tap["supported"]:
            counts["other_support"] += 1
        else:
            # motion_tap already checked zero raw, carried, kept and resolved RGB.
            counts["cleared"] += 1
        current.append(tap["current"] - raw["current"])
        delta.append(tap["output"] - raw["current"])
        bilateral.append(tap["output"] - raw["output"])
    if counts["changed_inputs"]:
        gaps.add(name + "_unmatched_inputs")
    if active and not cells:
        gaps.add(name + "_no_matched_staged_cells")
    if action in ("off", "remove") and not counts["cleared"]:
        gaps.add(name + "_no_isolated_loss")
    return dict(step=index, action=action, counts=counts, dispatch=di["dispatch"], reference_dispatch=fresh["dispatch"],
                elapsed_draws=elapsed, **motion_errors(current, delta, bilateral)), cells if active else previous_cells


def verify_lamp_series(folder, against=None):
    history = lamp_run(folder)
    if against is None:
        return history.report
    reference = lamp_run(against)
    require(lamp_pair_plan(folder, history, True) == lamp_pair_plan(against, reference, False),
            "Unmatched lamp release, settings, plan, asset or camera")
    require(history.run["actor"] != reference.run["actor"], "Reused editor actor across independent lamp runs")
    left, right = history.report, reference.report
    gaps = set(left["gaps"] + right["gaps"])
    steps, cells = [], {}
    for i in range(len(left["frames"])):
        step, cells = lamp_pair_step(i, history, reference, cells, gaps)
        steps.append(step)
    for key in ("retained", "positive"):
        if not any(s["counts"][key] for s in steps):
            gaps.add("no_matched_lamp_" + key)

    # Static portal controls must agree at the same positions on both runs.
    portal = {}
    for lane, response in left["comparison"].items():
        other = right["comparison"][lane]
        portal[lane] = response == other and response["positive_and_blocked"]
    if len(left["comparison"]["people"]["positions"]) > 1:
        lane = "hero_skin" if history.inputs["lamp_series"].get("live_pose") else "people"
        if not portal[lane]:
            gaps.add("no_paired_actor_portal_control")
    from . import lamp_series
    receivers = lamp_series.portal_receivers(history, reference, portal)
    gaps.update(receivers["gaps"])
    return dict(state="partial" if gaps else "observed", gaps=sorted(gaps), commit=left["commit"],
                steps=steps, paired_portal=portal, receiver_coverage=receivers, history=left, reference=right,
                scope="Linear DI irradiance Y at matched staged-light cells and their last active locations after "
                      "shutdown. Other contributors can remain. Zero-support history is checked per submission. "
                      "Fixed UVs do not identify the actor or track it. Portal counters are separate observations. "
                      "Unsampled draws and winning pixels remain unverified. No visual verdict.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--atlas-check", action="store_true", help="check local shadow maps from editor captures")
    mode.add_argument("--clip-check", action="store_true", help="check VSM intervals in native play-look clips")
    mode.add_argument("--lamp-series", action="store_true", help="check editor lamps, optionally against history off")
    mode.add_argument("--di-clip-check", action="store_true", help="check ranked lamps and fresh shadow history")
    args = parser.parse_args(argv)
    try:
        check = (verify_lamp_series if args.lamp_series else verify_motion if args.di_clip_check else verify_clip if args.clip_check
                 else verify_atlas if args.atlas_check else verify)
        result = check(args.report, args.against)
        print(json.dumps(result, indent=2, allow_nan=False))
        if check is verify and args.against and result["gaps"]:
            raise SystemExit(2)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

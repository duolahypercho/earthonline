"""Read completed native --light-check / --light-reference reports.

From native run python3 -m tools.earth_perf.light_receipts REPORT [--against REPORT].
Each report must contain the frozen camera plan and at least two named poses.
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


def pages(vsm, direct, requested):
    active, allocated, fallback = vsm["active"], vsm["allocated"], vsm["fallback_reason"]
    require(type(active) is bool and type(allocated) is bool, "invalid VSM state")
    require(direct["active"] is active and direct["fallback_reason"] == fallback
            and direct["mapped"] == vsm.get("mapped"), "VSM state disagrees with lighting submission")
    require((not active or allocated) and (active or isinstance(fallback, str) and fallback),
            "VSM missing allocation or fallback")
    require(not (requested is False and allocated), "VSM allocated despite explicit disable")
    result = dict(requested=requested, active=active, allocated=allocated, fallback=fallback,
                  mapped_last=vsm.get("mapped"), layout=vsm.get("layout"))
    window = vsm["shot"]
    if not allocated:
        require(window is None and vsm.get("mapped") is None, "unallocated VSM has page evidence")
        return result
    require(isinstance(window, dict), "missing VSM shot deltas")
    totals = vsm["totals"]
    for key in ("plans", "requested", "mapped", "unmapped", "allocations", "invalidated", "evicted",
                "static_redraws", "static_reuse", "posed_redraws", "receipts"):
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
    require(count(window["held_before"]) and window["held_after"] == totals["held"],
            "VSM residency window")
    if active:
        require(count(vsm["mapped"]) and 0 < vsm["mapped"] <= vsm["requested"]
                and window["plans"] and vsm["mapped"] <= window["mapped"],
                "no mapped pages for active VSM")
    else:
        require(not vsm.get("mapped"), "inactive VSM reports mapped pages")
    result.update(window={k: window[k] for k in ("plans", "requested", "mapped", "unmapped",
                  "allocations", "invalidated", "evicted", "static_reuse", "static_redraws", "receipts")},
                  returned_depth_samples=sample)
    return result


def probes(samples, masks, size, frame, active):
    require(samples["uv"] == UV and masks["count"] == len(UV), "wrong renderer probes")
    require(samples["frame"] == masks["frame"] == frame, "light probe frame")
    layers = samples["layers"]
    require("resolved" in layers, "missing resolved probes")
    require(("restir_diffuse" in layers) == active, "stale or missing DI layer")
    if active:
        require("normal" in layers and "diffuse_factor" in layers, "missing DI receiver layers")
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
    return {k: row[k] for k in ("attempted", "kept", "overflow", "eligible", "eligible_by_kind")}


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
            and ordered is routes["ordered"] and split == (routes["path"] == "split_direct")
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
        at += 212 + min(raw, 1024) * (68 if ordered else 64)
    require(di["sample_from"] == FRAMES-7 and len(data) == at + 8*len(uv)*(32 if fresh else 64),
            "DI probe record length")
    final = census(di["final_list"])
    require(final["attempted"] == counts[-1], "DI final light census")
    return final


def lighting(folder, name, shot, frame, size, check, reference):
    direct = shot["direct_lighting"]
    routes = direct["routes"]
    active = routes["active"]
    reason = routes["fallback_reason"]
    require(active is (not reference) and (reason is None if active else isinstance(reason, str) and reason),
            f"unexpected DI state (requested={not reference}, active={active}, fallback={reason})")
    ownership = routes["eligible_diffuse_routes"]
    a, b, c = [ownership[k] for k in ("clustered", "stochastic", "path_trace")]
    require(all(map(count, (a, b, c))) and a | b | c == 15 and not (a & b or a & c or b & c)
            and bool(b & 1) == active and (not b if reference else not c),
            "overlapping or missing diffuse ownership")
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
        require(check["reference"] is True and not di and not data.exists()
                and routes["path"] in ("clustered", "path_trace"), "stochastic evidence on reference")
    else:
        require(routes["path"] in ("stochastic", "split_direct"), "unrecognized stochastic path")
        actual = inputs(data, di, routes, size, UV, frame, check)
        if routes["source_list"] == "sky_frame" and gathered:
            require(actual == gathered and di["final_list"]["eligible_words"] == sky["eligible_words"],
                    "DI and shared sky support differ")
    return dict(requested=not reference, active=active, fallback=reason, path=routes["path"],
                diffuse_classes={"clustered": a, "stochastic": b, "path_trace": c},
                source_status=direct["source_status"], sky=gathered, submitted_di=actual,
                local_atlas=direct["local_atlas"], receiver_masks=probes_seen)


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
    settings = folder / "settings.json"
    return dict(folder=folder, poses=poses, checks=checks, commit=commits[0], common=common,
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
    lights = lighting(folder, name, shot, frame, size, entry, run["reference"])
    return dict(name=name, camera=key, time_of_day=shot["time_of_day"], weather=shot["weather"], size=size,
                frame=frame, vsm=shadow, lights=lights, linear=stats), y


def verify(folder, against=None):
    runs = [plan(Path(path)) for path in (folder, against) if path is not None]
    if len(runs) == 2:
        a, b = runs
        require(all(a[k] == b[k] for k in ("common", "settings", "commit")), "unmatched release inputs")
        require(a["reference"] != b["reference"] or a["requested"] != b["requested"], "no switch contrast")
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
            shots.append(row)
            images.append(image)
        result = {"shot": shots[0]}
        if len(shots) == 2:
            a, b = shots
            require(all(a[k] == b[k] for k in ("name", "camera", "time_of_day", "weather", "size")),
                    f'{a["name"]} actual camera or conditions differ')
            result["against"] = b
            x, y = images
            result["linear_difference_cd_m2"] = dict(
                mean_absolute=sum(abs(u-v) for u, v in zip(x, y))/len(x),
                mean_signed=(sum(x)-sum(y))/len(x))
        results.append(result)
    return dict(commit=runs[0]["commit"], poses=results, scope=[
        "Fixed submitted views only. VSM depth feedback accepted during convergence can lag its draw.",
        "Light eligibility is before range and visibility. Probe masks describe four samples before filtering.",
        "Linear differences cover the whole image. Stills cannot prove isolated lamp energy, motion or temporal noise.",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.report, args.against), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

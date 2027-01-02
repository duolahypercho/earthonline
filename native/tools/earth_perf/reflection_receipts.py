"""Validate the optional opaque reflection samples in paired native clips.

Addresses refer to rr_temporal's full-rate receiver, which can differ from
the nearest sampled normal. The clip driver checks build, plan, switches,
frame clocks and current draw submissions before calling attach().
"""
from collections import Counter
import math
from statistics import fmean, pvariance
from struct import pack, unpack

from .light_receipts import LW, count, finite, require


SWITCH = "lumen-reflections"


def _address(uv, size):
    # Same positive round and f32 product as light_samples::pixel.
    def f32(x):
        return unpack("f", pack("f", x))[0]
    return [min(n-1, math.floor(f32(f32(v) * n) + .5)) for v, n in zip(uv, size)]


def _vector(v, n, valid=finite):
    return isinstance(v, list) and len(v) == n and all(map(valid, v))


def _layer(samples, name, size, fmt, i, target):
    """The optional wall grid also addresses donors away from the patch center."""
    layer = samples["layers"][name]
    require(_vector(layer["size"], 2, count) and layer["size"] == size and layer["format"] == fmt
            and len(layer["patches"]) == len(samples["uv"]), f"Invalid {name} layout")
    p = layer["patches"][i]
    require(_vector(p["pixel"], 2, count) and p["pixel"] == _address(samples["uv"][i], size)
            and _vector(p["rgba"], 4), f"Invalid {name} center")
    if p["pixel"] == target:
        return p["rgba"]
    matches = [r["rgba"] for r in p.get("wall_grid", {}).get("rows", []) if r["pixel"] == target]
    if matches:
        require(len(matches) == 1 and _vector(matches[0], 4), f"Invalid {name} donor")
        return matches[0]


def _tap(samples, full, i, p, history, bound):
    uv = samples["uv"][i]
    require(_vector(uv, 2) and all(0 <= v <= 1 for v in uv), "Invalid reflection UV")
    half = [max(1, x//2) for x in full]
    hp = _address(uv, half)
    receiver = [2*x for x in hp]
    require(_vector(p["pixel"], 2, count) and p["pixel"] == hp
            and _vector(p["receiver_pixel"], 2, count) and p["receiver_pixel"] == receiver,
            "Misaddressed reflection receiver")
    z = _layer(samples, "ray_depth", half, "R32Float", i, hp)[0]
    output = _layer(samples, "ray_radiance", half, "Rgba16Float", i, hp)
    env = _layer(samples, "environment", full, "Rgba16Float", i, receiver)
    normal = _layer(samples, "normal", full, "Rgb10a2Unorm", i, receiver)
    if "receiver_normal" in p:
        exact = p["receiver_normal"]
        require(_vector(exact, 4) and all(0 <= v <= 1 for v in exact)
                and (normal is None or exact == normal), "Wrong reflection receiver normal")
        normal = exact
    rough, lake, n = p["roughness"], p["lake"], p["frames"]
    reveal = p.get("disoccluded")
    require(reveal is None or type(reveal) is bool, "Invalid reflection disocclusion flag")
    require(finite(rough) and 0 <= rough <= 1 and type(lake) is bool
            and (env is None or (rough == abs(env[3]) and lake == (env[3] < 0))),
            "Wrong receiver finish")
    require(_vector(p["input"], 4) and _vector(p["temporal"], 4) and _vector(p["moments"], 2)
            and finite(n), "Invalid reflection values")
    mean, second = p["moments"]
    require(mean >= 0 and second >= 0 and mean**2 <= second*1.0001 + 1e-10,
            "Impossible luminance moments")
    if reveal:
        require(z > 0 and rough > .06 and history is not False and n == 1
                and p["temporal"] == p["input"], "Stale or impossible reflection disocclusion")
    if z < 0:
        require(z == -1 and n == mean == second == 0 and not any(p["temporal"] + output),
                "Stale reflection on an untraced receiver")
        return dict(reason="untraced")
    require(z > 0 and 1 <= n <= bound, "Invalid reflection history count")
    # A mirror never averages. Native control reports no camera eligibility
    # bit, so a false status bit there must not be interpreted as a cut.
    if rough <= .06 or history is False:
        require(n == 1 and p["temporal"] == p["input"], "Stale reflection after reset or on mirror")
    if lake:
        return dict(reason="lake")
    if normal is None:
        return dict(reason="missing_receiver_normal")
    if not .25 <= normal[3] < .85:
        return dict(reason="not_opaque")

    def y(v):
        return sum(c*w for c, w in zip(v, LW))
    return dict(pixel=receiver, normal=normal, depth=z, roughness=rough, frames=n, disoccluded=reveal,
                band="mirror" if rough < .06 else "glossy" if rough < .4 else "rough",
                input=y(p["input"]), temporal=y(p["temporal"]), output=y(output),
                history_variance=max(0., second - mean**2))


def attach(out, row, requested):
    """Append receiver evidence to one validated draw. Older clips omit the section."""
    samples = row["light_samples"]
    if "reflection_filter" not in samples:
        return
    r = samples["reflection_filter"]
    d = row["lumen_denoiser"]
    passes = row["lumen_evidence"]["draw_submissions"]["passes"]
    mode, trace = passes["reflections"], passes["rt_reflection_trace"]
    enabled = r["lumen"]
    require(count(r["frame"]) and r["frame"] == samples["frame"] == out["scene_frame"]
            and 1 <= len(samples["uv"]) <= 32 and len(r["patches"]) == len(samples["uv"]),
            "Stale reflection filter or incomplete taps")
    require(type(enabled) is bool and (requested is None or mode["requested"] is requested)
            and d["active"] is enabled and mode["pipeline_attached"] is enabled
            and (mode["status"] == "submitted") is enabled
            and trace["status"] == "submitted" and count(trace["after"]) and trace["after"] > 0
            and d["fallback_reason"] == (None if enabled else "native_reflection_resolve")
            and count(d["lumen_frames"]) and d["lumen_frames"] == mode["after"]
            and count(d["spatial_steps"]) and (d["spatial_steps"] > 0) is enabled
            and type(d["previous_camera_available"]) is bool
            and finite(d["max_frames"]) and d["max_frames"] >= 1, "Wrong reflection dispatch")
    history = d["previous_camera_available"] if enabled else None
    # --still-settle can multiply the published base limit by four.
    taps = [_tap(samples, out["view"]["size"], i, p, history, 4*d["max_frames"])
            for i, p in enumerate(r["patches"])]
    out["reflection_filter"] = dict(lumen=enabled, camera_history=history, dispatch=trace["after"],
                                    lumen_dispatch=mode["after"], taps=taps)
    opaque = [t for t in taps if "reason" not in t]
    reused = sum(t["frames"] > 1 for t in opaque)
    out["tasks"]["P-L19"] = dict(
        state=("measured" if reused else "unmeasured") if enabled else "fallback",
        scope="Opaque receiver taps. Reuse means history above one. A reveal requires four nearer reprojected depths.",
        counters=dict(opaque=len(opaque), reused=reused, single=len(opaque)-reused,
                      tagged=sum(t["disoccluded"] is not None for t in opaque),
                      disoccluded=sum(t["disoccluded"] is True for t in opaque),
                      rejected=dict(Counter(t["reason"] for t in taps if "reason" in t))))


def _metrics(rows, runs, side, step):
    values = [pair[side] for pair in rows]
    out = dict(reused=sum(t["frames"] > 1 for t in values),
               single=sum(t["frames"] == 1 for t in values),
               mean_frames=fmean(t["frames"] for t in values) if values else None,
               mean_history_variance=fmean(t["history_variance"] for t in values) if values else None)
    total = sum(map(len, runs))
    # Pool variance *within* fixed receiver runs. Mixing their means would
    # count differences between materials and rooms as temporal noise.
    out["variance"] = {k: sum(len(g)*pvariance(p[side][k] for p in g) for g in runs)/total
                       for k in ("input", "temporal", "output")} if total else None
    # Both estimates must use exactly the same adjacent draws. If either
    # input held constant the two hypotheses cannot be distinguished.
    changed = [(a, b) for g in runs for a, b in zip(g, g[1:])
               if all(x["input"] != y["input"] for x, y in zip(a, b))] if step == 1 else []
    # A changed input right after a reset says nothing about history lag.
    histories = [(a, b) for a, b in changed if all(t["frames"] > 1 for t in b)]

    def lag(pairs):
        moving = [(a[side], b[side]) for a, b in pairs]
        return {stage: dict(current=fmean(abs(b[stage]-b["input"]) for a, b in moving),
                            previous=fmean(abs(b[stage]-a["input"]) for a, b in moving))
                for stage in ("temporal", "output")} if moving else None

    out.update(lag_pairs=len(changed), lag_mae=lag(changed),
               lag_with_both_histories=len(histories), history_lag_mae=lag(histories))
    return out


def _surface(t):
    return t["pixel"], t["normal"], t["roughness"], t["depth"]


def _pose(draw):
    v = draw["view"]
    return v["camera"], v.get("lens"), v["time_of_day"]


def _response(t):
    return dict(frames=t["frames"], temporal_minus_input=t["temporal"]-t["input"],
                output_minus_input=t["output"]-t["input"])


def compare(series, reference, switch):
    """Pair by simulation draw and receiver. A missing frame breaks all runs."""
    if switch != SWITCH:
        return dict(state="unmeasured", reason="Different clip switch")
    require(len(series) == len(reference) >= 2, "Reflection clip lengths")
    step = series[1]["frame"] - series[0]["frame"]
    require(step > 0, "Invalid reflection sequence")
    rows = {k: [] for k in ("mirror", "glossy", "rough")}
    runs = {k: [] for k in rows}
    rejected = Counter()
    current = {}
    resets, transitions, gaps, reveals = [], [], [], []
    previous = previous_pair = None
    fixed = all(_pose(a) == _pose(series[0]) for a in series)
    order = None
    for a, b in zip(series, reference):
        frame = a["frame"]
        require(a["view"] == b["view"] and a["uv"] == b["uv"] == series[0]["uv"]
                and a["scene_frame"] == b["scene_frame"]
                and frame == b["frame"] and (not previous or frame == previous["frame"] + step
                                             and a["scene_frame"] == previous["scene_frame"] + step),
                "Unmatched reflection clip frame")
        left, right = a.get("reflection_filter"), b.get("reflection_filter")
        if not left or not right or left["lumen"] == right["lumen"]:
            reason = "no_diagnostics" if not left or not right else "no_opposite_mode"
            rejected[reason] += len(a["uv"])
            current.clear()
            previous = a
            previous_pair = None
            continue
        require(order is None or order == left["lumen"], "Reflection roles changed in clip")
        order = left["lumen"]
        on, off = (left, right) if order else (right, left)
        require(len(on["taps"]) == len(off["taps"]) == len(a["uv"]), "Missing paired reflection")
        if step == 1:
            require(on["dispatch"] == off["dispatch"], "Unmatched reflection dispatch clocks")
        if previous_pair:
            deltas = [new["dispatch"]-old["dispatch"] for new, old in zip((on, off), previous_pair)]
            deltas.append(on["lumen_dispatch"] - previous_pair[0]["lumen_dispatch"])
            require(all(0 < n <= step for n in deltas), "Stale or repeated reflection dispatch")
            if min(deltas) < step:
                gaps.append(frame)
                current.clear()
        previous_pair = on, off
        if on["camera_history"] is False:
            resets.append(frame)
            current.clear()
        for i, (x, y) in enumerate(zip(on["taps"], off["taps"])):
            why = x.get("reason") or y.get("reason")
            if why or _surface(x) != _surface(y):
                rejected[why or "receiver_mismatch"] += 1
                current.pop(i, None)
                continue
            band = x["band"]
            pair = x, y
            rows[band].append(pair)
            if x.get("disoccluded") or y.get("disoccluded"):
                # Even a static camera can reveal a moving foreground.
                # No variance or lag pair should span that boundary.
                prior = current.pop(i, None)
                if x.get("disoccluded") and y.get("disoccluded"):
                    event = dict(frame=frame, tap=i, pixel=x["pixel"], band=band, roughness=x["roughness"],
                                 depth=x["depth"], lumen=_response(x), native=_response(y))
                    # Only the previous *paired* tap can establish that the
                    # foreground left this screen position on a fixed camera.
                    if fixed and step == 1 and prior:
                        old = prior[-1][0]
                        if x["depth"] - old["depth"] > .03*x["depth"] + .1:
                            event["foreground"] = dict(frame=frame-1, depth=old["depth"], band=old["band"],
                                                       receiver_class=old["normal"][3])
                    reveals.append(event)
            if i in current:
                old = current[i][-1][0]
                same_pose = _pose(a) == _pose(previous)
                # Allow subpixel depth jitter against the first sample only,
                # never an accumulation of small steps across a moving plane.
                first = current[i][0][0]
                if (not same_pose or x["normal"] != first["normal"] or x["roughness"] != first["roughness"]
                        or abs(x["depth"]-first["depth"]) > .001*first["depth"]):
                    # A depth jump at a screen coordinate does not establish
                    # visibility of the same world point after reprojection.
                    jump = abs(x["depth"]-old["depth"]) > .03*x["depth"] + .1
                    if step == 1 and (jump or old["band"] != band or
                                      abs(x["roughness"]-old["roughness"]) > .08):
                        transitions.append(dict(
                            frame=frame, tap=i, before=old["band"], after=band,
                            depth_change=x["depth"]-old["depth"], same_pose=same_pose,
                            farther=jump and x["depth"] > old["depth"],
                            lumen=_response(x), native=_response(y)))
                    current.pop(i)
            if i not in current:
                current[i] = []
                runs[band].append(current[i])
            current[i].append(pair)
        previous = a
    bands = {}
    for band, pairs in rows.items():
        stable = [g for g in runs[band] if len(g) >= 3]
        tagged = [(x, y) for x, y in pairs if x.get("disoccluded") is not None and y.get("disoccluded") is not None]
        events = sum(x["disoccluded"] and y["disoccluded"] for x, y in tagged)
        bands[band] = dict(paired=len(pairs), stationary_runs=len(stable),
                           reprojection=dict(tagged=len(tagged), both_disoccluded=events,
                                             disagreement=sum(x["disoccluded"] != y["disoccluded"] for x, y in tagged)),
                           stationary_taps=sum(map(len, stable)),
                           lumen=_metrics(pairs, stable, 0, step), native=_metrics(pairs, stable, 1, step))
    total = sum(map(len, rows.values()))
    return dict(
        state="observed" if total else "unmeasured", paired=total, rejected=dict(rejected),
        stride=step, fixed_camera=fixed, camera_resets=resets, dispatch_gaps=gaps, transitions=transitions, bands=bands,
        disocclusions=reveals,
        scope="Linear luminance at paired opaque reflection texels. Repeated pose, normal, finish "
              "and depth within 0.1% are surface proxies. Variance includes motion and changing light. "
              "Lag compares to each mode's own input on adjacent draws only. The switch also "
              "changes input resolve. Resets include cold starts. Transitions are screen-space "
              "candidates only. Disocclusions require four valid nearer depths rejected in both "
              "reprojections. This omits partial edges and untraced donors. Neither control nor "
              "instantaneous input is truth.")


def capture(identity, spec, doc):
    """Pair the actual native view with the frozen crossing request."""
    line = doc["command_line"]
    require(sum(line.count(prefix + SWITCH) for prefix in ("--", "--no-")) == 1,
            "Ambiguous reflection control")
    if doc.get("settle_at_start", {}).get("settled") is not True:
        identity.setdefault("unsettled", set()).add(spec["name"])
    walk = spec.get("dog_walk")
    if walk is not None:
        speed = walk.get("speed", 1.1)
        require(_vector(walk["from"], 2) and _vector(walk["to"], 2) and finite(speed),
                "Invalid crossing request")
        if speed > 0 and walk["from"] != walk["to"]:
            identity.setdefault("crossings", set()).add(spec["name"])


def summary(comparisons, identity):
    """Demand history measurements across the paired clips, never a dispatch alone."""
    bands = {k: dict(paired=0, stationary=[], disocclusions=0, crossings=0)
             for k in ("mirror", "glossy", "rough")}
    gaps = []
    crossings = []
    for row in comparisons:
        name = row["name"]
        result = row["reflection_filter"]
        require(row["switch"] == SWITCH, "Wrong reflection comparison")
        if name in identity.get("unsettled", ()):
            gaps.append(f"{name}: unsettled start")
        if result["stride"] != 1 or result["dispatch_gaps"]:
            gaps.append(f"{name}: nonconsecutive draws")
        for reason in ("no_diagnostics", "no_opposite_mode"):
            if result["rejected"].get(reason):
                gaps.append(f"{name}: {reason}")
        for key, band in result["bands"].items():
            total = bands[key]
            total["paired"] += band["paired"]
            tags = band["reprojection"]
            total["disocclusions"] += tags["both_disoccluded"]
            if tags["tagged"] != band["paired"]:
                gaps.append(f"{name}: missing {key} disocclusion data")
            if band["lumen"]["lag_with_both_histories"]:
                total["stationary"].append(name)
        if name in identity.get("crossings", ()):
            for event in result["disocclusions"]:
                if "foreground" in event:
                    bands[event["band"]]["crossings"] += 1
                    crossings.append(dict(clip=name, **event))
    for key in ("glossy", "rough"):
        if not bands[key]["stationary"]:
            gaps.append(f"{key}: missing stationary variance and changing adjacent inputs with history")
    if not crossings:
        gaps.append("No paired foreground departure during a fixed-camera crossing")
    return dict(paired=True, state="unmeasured" if gaps else "measured", gaps=gaps,
                exe_sha256=identity["exe_sha256"], bands=bands, crossings=crossings,
                scope="Variance and lag are per-clip, by receiver roughness. Mirrors have no temporal averaging. "
                      "Crossings require a nearer matched receiver one draw earlier and four rejected nearer "
                      "depths on both sides. A scripted walk does not identify the occluder. Missing events "
                      "in a band do not establish behavior there.")

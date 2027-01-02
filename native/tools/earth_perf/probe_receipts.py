"""Native Lite and probe comparisons on the same saved half-rate GI receivers."""
import math
from statistics import fmean

from . import contact_pixels, lumen_receipts as receipts, sun_reuse
from .light_receipts import flag
from .lumen_receipts import check, count, counts, number
from .radiosity_receipts import luma


SWITCHES = dict(lite="lumen-lite", adaptive="lumen-adaptive-probes",
                spatial="probe-spatial-filter", guided="probe-aim-rays")


def inputs(root, role):
    """One explicit switch per experiment, including the off controls."""
    specs, vsm, (commit, args, settings) = sun_reuse.clip_plan(root)
    meta = receipts.read(root / "inputs.json")
    grid = receipts.clip_grid(root, meta)
    check(meta.get("lumen_clip_evidence") is True and grid and not any(c.get("hud") for c in specs),
          "Missing frozen probe grid or unobstructed clip")
    probes = role not in ("lite", "base")
    flags = {key: role == name for name, key in SWITCHES.items()}
    flags.update({k: probes for k in ("lumen-screen-probes", "lumen-probe-visibility",
                                      "lumen-isolated-gather", "lumen-fallback-list")})
    flags.update({k: False for k in ("lumen-restir-gather", "gi-contact", "dynamic-res", "room-contact-shade")})
    if probes:
        flags["lumen-probe-cull"] = False
    flags.update({k: True for k in ("rt-gi", "light-field", "radiance-cache", "lumen-radiance-cache",
                                    "light-samples", "scene-light-capture", "devlogs", "ray-waves")})
    for name, enabled in flags.items():
        check(args.count("--" + name) + args.count("--no-" + name) == 1 and flag(args, name) is enabled,
              f"{role} requires one explicit {name} setting")
    for key in ("lumen-reflections", "lumen-hit-cache"):
        if flag(args, key) is not None:
            flags[key] = flag(args, key)
    if role in SWITCHES:
        args[args.index("--" + SWITCHES[role])] = "--no-" + SWITCHES[role]
    return (specs, vsm, commit, args, settings, grid), flags


def attach(row, out, role, previous):
    """Bind the actual gather and recorded receiver taps to this GI submission."""
    samples = row["light_samples"]
    info = out["probe_draw"] = dict(role=role, gap=None)
    if not out["taps"]:
        info["gap"] = out["state"] if out["state"] != "recorded" else "unaligned GI samples"
        return
    route = samples.get("gi_route") or {}
    stamp = route.get("contact")
    if route.get("status") != "recorded" or not stamp:
        info["gap"] = "no current GI sample stamp"
        return
    trace = out["gi_trace"]
    scene, traced, gi = counts(stamp, "scene_frame gi_trace gi_frame")
    check(scene == out["scene_frame"] and gi >= traced == trace > 0 and count(route["frame"]) and route["frame"]
          and stamp["active"] is False and stamp["submitted_frames"] == 0,
          "Stale GI draw or enabled contact")
    info.update(gi_frame=gi, history_frame=route["frame"])
    prior = (previous or {}).get("probe_draw", {})
    if "gi_frame" in prior:
        elapsed = out["frame"] - previous["frame"]
        check(gi - prior["gi_frame"] == elapsed == trace - previous["gi_trace"]
              and (route["frame"] - prior["history_frame"] == elapsed or route["frame"] <= elapsed),
              "Mismatched probe cadence")
    if stamp["light_field"] is not True or stamp["room_shade_made"] is not False:
        info["gap"] = "inactive light field or additional room shade"
        return
    out["gi_draw"] = receipts.gi_draw(row, out, receipts.FIELD, True, previous)
    if out["gi_draw"]["gap"]:
        info["gap"] = out["gi_draw"]["gap"]
        return
    full = out["view"]["size"]
    half = [max(1, d//2) for d in full]
    layers = samples["layers"]
    check(route["active"] == full and all(layers[k]["size"] == full for k in ("normal", "environment", "diffuse_factor"))
          and all(layers[k]["size"] == half for k in ("gi_depth", "gi_irradiance", "gi_moments"))
          and len(route["patches"]) == len(layers["gi_moments"]["patches"])
          == len(layers["diffuse_factor"]["patches"]) == len(out["taps"]),
          "Wrong active GI extent")
    probes = role not in ("lite", "base")
    final = row["lumen"]["final_gather"]
    lite = final["lite"]
    check(lite["requested"] is (role == "lite") and final["restir"]["requested"] is False
          and final["restir"]["active"] is False,
          "Incorrect Lite request or competing ReSTIR gather")
    owner = "screen probes" if probes else "lumen-lite" if role == "lite" else "receiver rays"
    if out["owner"] != owner:
        info["gap"] = lite.get("reason") if role == "lite" else f"expected {owner}"
        info["gap"] = info["gap"] or "missing GI owner"
        return
    check(lite["specialized"] is (role == "lite") and lite["active"] is (role == "lite")
          and counts(lite, "submitted_frames") == [trace if role == "lite" else 0],
          "Stale Lite submission")
    check(all(out["submissions"][k] == ("submitted" if probes else "disabled")
              for k in ("screen_probes", "probe_visibility")), "Wrong screen-probe submission")
    if probes:
        receipts.gather_support(row, out, False)
        sampling(row, out, info, role, gi, full)
    else:
        info.update(out["tasks"]["P-L11"]["counters"])
        if role == "lite":
            check(lite["supported"] is True and lite["reason"] is None
                  and info["receivers"] + info["fallback"] <= math.prod(half), "Invalid Lite route")
    if info["gap"]:
        return
    # The same additive-branch taps are emitted with explicit --no-gi-contact.
    out["contact_display"] = dict(gap=None)
    contact_pixels.bind_taps(out, samples, dict(size=full))
    if out["contact_display"]["gap"]:
        info["gap"] = out["contact_display"]["gap"]
        return
    for i, (tap, patch) in enumerate(zip(out["taps"], route["patches"])):
        moments = layers["gi_moments"]["patches"][i]
        rgb = layers["gi_irradiance"]["patches"][i]
        material = layers["diffuse_factor"]["patches"][i]
        check(patch["raster_pixel"] == tap["pixel"] == material["pixel"]
              and len(material["rgba"]) == 4 and all(map(number, material["rgba"]))
              and patch["half_pixel"] == moments["pixel"] == rgb["pixel"],
              "Mismatched GI history address")
        if tap["gi"] is None:
            continue
        age = patch["effective_history_frames"]
        check(number(age) and age >= 1 and age == moments["rgba"][0]
              and patch["filtered_rgb"] == rgb["rgba"][:3], "Stale filtered probe or history")
        tap.update(history=age, rgb=patch["filtered_rgb"], diffuse=material["rgba"][:3])
        if not probes:
            field = patch.get("lite_field")
            if type(field) is not bool:
                info["gap"] = "no sampled field-versus-ray decision"
                return
            check(not field or role == "lite", "Field sample on the receiver-ray control")
            tap["lite_field"] = field
        else:
            tap["owns_pixel"] = patch.get("owns_pixel") is True
    if not probes:
        tagged = {tuple(t["pixel"]): t["lite_field"] for t in out["taps"] if "lite_field" in t}
        check(sum(tagged.values()) <= info["receivers"] and
              (role != "lite" or len(tagged) - sum(tagged.values()) <= info["fallback"]),
              "Sampled choices exceed measured field or fallback receivers")
        for tap, patch, rgb in zip(out["taps"], route["patches"], layers["gi_irradiance"]["patches"]):
            tap["edge"] = edge(patch.get("edge"), half, layers["gi_irradiance"]["side"], rgb, role)
            if tap["edge"]:
                for sample in tap["edge"].values():
                    if sample["half_pixel"] == patch["half_pixel"]:
                        check(tap.get("lite_field") is sample["lite_field"] and tap["depth"] == sample["depth"],
                              "Edge conflicts with sampled field choice")


def edge(pair, half, span, rgb, role):
    """The native patch reports adjacent texels on opposite sides of its largest depth jump."""
    if pair is None:
        return None
    origin = rgb["origin"]
    check(len(origin) == 2 and count(span) and span > 1 and
          all(count(v) and v + span <= n and v <= x < v+span for v, n, x in zip(origin, half, rgb["pixel"])),
          "Incorrect GI patch origin")
    near, far = pair["near"], pair["far"]
    for side in (near, far):
        check(len(side["half_pixel"]) == 2 and all(count(x) and v <= x < v+span
                                                   for x, v in zip(side["half_pixel"], origin))
              and type(side.get("lite_field")) is bool and (role == "lite" or not side["lite_field"])
              and number(side["depth"]) and side["depth"] > 0
              and len(side["rgb"]) == 3 and all(map(number, side["rgb"])), "Invalid Lite edge")
        if side["half_pixel"] == rgb["pixel"]:
            check(side["rgb"] == rgb["rgba"][:3], "Edge conflicts with sampled GI")
    check(near["depth"] < far["depth"] and
          sum(abs(x-y) for x, y in zip(near["half_pixel"], far["half_pixel"])) == 1,
          "Lite contrast requires adjacent valid depth samples")
    return pair


def sampling(row, out, info, role, gi, full):
    data = out["probes"]
    if data.get("waves") is not True:
        info["gap"] = "no probe wave trace"
        return
    check(data["gi_frame"] == gi, "Missing current wave trace")
    for key, name in (("guided", "guided"), ("adaptive", "adaptive"), ("filter", "spatial")):
        choice = data[key]
        check(choice["requested"] is (name == role) and type(choice["active"]) is bool
              and (not choice["active"] or choice["requested"]), f"Wrong {key} control")
        if choice["active"] is not (name == role):
            info["gap"] = choice.get("reason") or f"incorrect {key} owner"
            return
        check(not choice["active"] or choice["reason"] is None, "Active probe feature reported fallback")
    filtered = out["tasks"]["P-L16"]["counters"]
    check(counts(data, "filter_mode") == [2 if role == "spatial" else 0]
          and (role == "spatial" or not filtered or not filtered["cells"]), "Mismatched spatial pass")
    info["filter_changed"] = filtered["radiance_changed"] if filtered else 0
    if role == "spatial" and not (filtered and filtered["cells"]):
        info["gap"] = "no observed spatial filter cells"
        return
    trace = row["lumen_evidence"]["surface_cache"]["counters"].get("probe_trace")
    if not trace:
        info["gap"] = "no independent probe counts"
        return
    info["trace"] = trace
    recorded, probes, rays, elected, child, extra, attempts, served = counts(
        trace, "tiles probes rays child_elected child_probes child_rays child_attempts child_receivers")
    tiles = math.prod((n + 15)//16 for n in full)
    check(probes <= recorded == tiles and rays <= probes * 64
          and child <= elected <= tiles and extra == child * 64 and elected <= attempts
          and (role == "adaptive" or not (attempts or served)), "Impossible probe counts")
    if not probes or not rays:
        info["gap"] = "no uniform directions"
        return
    if role == "adaptive":
        sample = data["placements"]
        if sample is None:
            info["gap"] = "no current adaptive placements"
            return
        check(sample["gi_frame"] == gi and elected == sample["children"]
              and served <= attempts == sample["refused"] <= math.prod(n//2 for n in full)
              and (not served or (child and extra)), "Child probes disagree with current placements")
        info["placements"] = sample
    plan = data["guided_plan"]
    if role != "guided":
        check(plan is None and rays == 64 * probes, "Fixed uniform direction count changed")
        return
    if not plan or plan.get("gi_frame") != gi:
        info["gap"] = "no current guided plan"
        return
    n, issued, even, shared, multi, cold = counts(
        plan, "probes rays even_rays shared_blocks cells_with_more_rays probes_without_last_frame")
    # With culling explicitly disabled, pa_plan_all reads all 64 cells.
    # Each shared block frees three rays. An extra cell takes three until
    # eligible destinations run out (aim.wgsl::pa_make).
    check(count(plan["gi_frame"]) and n == probes and issued == rays and even == 64*n
          and plan["same_ray_count"] is (issued == even)
          and cold <= n and shared <= 16*(n-cold) and multi <= 64*(n-cold)
          and (shared or (not multi and issued == even))
          and even - issued == 3*(shared - multi), "Guided counts disagree with the current main grid")
    info["plan"] = plan


def same_receiver(taps):
    first = taps[0]
    return all(t.get("rgb") is not None and t["normal"][3] >= .25 and t["traced_add"]["adds"] == 1
               and t["traced_add"]["ao"] == 1. and t.get("owns_pixel", True)
               and all(t[k] == first[k] for k in ("pixel", "depth", "roughness", "normal", "diffuse")) for t in taps)


def delta(pairs):
    values = [a["gi"] - b["gi"] for a, b in pairs]
    return dict(count=len(values), changed=sum(a["rgb"] != b["rgb"] for a, b in pairs),
                signed=fmean(values) if values else None, absolute=fmean(map(abs, values)) if values else None)


def cut(before, now):
    # Two sufficient reset conditions from camera.rs::history_continues.
    def forward(c):
        y, p = c[3:]
        return math.sin(y)*math.cos(p), math.sin(p), -math.cos(y)*math.cos(p)
    return math.dist(before[:3], now[:3]) > 25 or sum(a*b for a, b in zip(forward(before), forward(now))) <= 0


def contrast(matches):
    """Relative leakage risk on the darker side and loss of contrast across a depth jump."""
    edges = {}
    for lit, base in matches:
        a, b = lit["edge"], base["edge"]
        if not a or not b or any(a[k][f] != b[k][f] for k in ("near", "far") for f in ("half_pixel", "depth")):
            continue
        if b["far"]["depth"] <= 1.05 * b["near"]["depth"]:
            continue
        low, high = sorted(("near", "far"), key=lambda k: luma(b[k]["rgb"]))
        dark, bright = luma(b[low]["rgb"]), luma(b[high]["rgb"])
        if dark == bright or not a[low]["lite_field"]:
            continue
        lit_dark, lit_bright = luma(a[low]["rgb"]), luma(a[high]["rgb"])
        key = tuple(tuple(b[k]["half_pixel"]) for k in (low, high))
        edges[key] = dict(dark=key[0], bright=key[1], bright_field=a[high]["lite_field"],
                          base_dark=dark, lite_dark=lit_dark,
                          base_contrast=bright-dark, lite_contrast=lit_bright-lit_dark,
                          dark_delta=lit_dark-dark, contrast_delta=(lit_bright-lit_dark)-(bright-dark))
    return list(edges.values())


def directions(evidence, reset):
    """Compare the same main grid on this draw, independently of added child work."""
    fixed = evidence["fixed"]["trace"]
    plan = evidence["guided"]["plan"]
    check(all((e["trace"]["tiles"], e["trace"]["probes"]) == (fixed["tiles"], fixed["probes"])
              for e in evidence.values()) and plan["even_rays"] == fixed["rays"],
          "Uniform probe grid differs from the fixed control")
    if reset:
        check(plan["probes_without_last_frame"] == fixed["probes"] and not plan["shared_blocks"]
              and not plan["cells_with_more_rays"] and plan["same_ray_count"]
              and plan["rays"] == fixed["rays"], "Guided history crossed a reset")
    measured = {}
    for name, entry in evidence.items():
        trace = entry["trace"]
        main, extra = trace["rays"], trace["child_rays"]
        total = main + extra
        measured[name] = dict(uniform_rays=main, child_probes=trace["child_probes"], child_rays=extra,
                              total_rays=total, total_minus_fixed=total-fixed["rays"])
    return dict(tiles=fixed["tiles"], probes=fixed["probes"], fixed_rays=fixed["rays"],
                guided_even_rays=plan["even_rays"], guided_unused=plan["even_rays"]-plan["rays"],
                measured=measured)


def compare_clip(clips, control):
    """Intersect the control and every arm before crediting a change."""
    expected = {"base": {"lite", "base"}, "fixed": {"adaptive", "fixed", "spatial", "guided"}}
    check(control in expected and set(clips) == expected[control], "Wrong comparison roles")
    arms = [name for name in clips if name != control]
    draws, gaps, edges = [], [], []
    previous = None
    changed = set()
    resets = recovered = moving = 0
    same = 0
    lengths = {len(series) for series in clips.values()}
    check(len(lengths) == 1 and min(lengths) > 1, "Unmatched or empty probe clips")
    for group in zip(*clips.values()):
        by_name = dict(zip(clips, group))
        base = by_name[control]
        frame, camera = base["frame"], base["view"]["camera"]
        check(all(d["view"] == base["view"] and d["uv"] == base["uv"] for d in group),
              "Unmatched receiver grid, lens or view")
        evidence = {name: d["probe_draw"] for name, d in by_name.items()}
        check(all(evidence[name]["role"] == name and d["frame"] == frame for name, d in by_name.items()),
              "Mismatched probe role or source tick")
        draw = dict(frame=frame, roles=evidence)
        draws.append(draw)
        if any(e["gap"] for e in evidence.values()):
            gaps.append(f"frame {frame} lacks a current gather")
            previous = None
            continue
        check(len({e["history_frame"] for e in evidence.values()}) == 1,
              "Different GI jitter or history frame")
        jump = previous is not None and frame == draws[-2]["frame"] + 1 and cut(previous, camera)
        motion = previous is not None and camera != previous and not jump
        moving += int(motion)
        same = same+1 if camera == previous else 1
        previous = camera
        common = []
        check(len({len(d["taps"]) for d in group}) == 1, "Inconsistent probe tap count")
        for taps in zip(*(d["taps"] for d in group)):
            if same_receiver(taps):
                common.append(dict(zip(clips, taps)))
        draw.update(reset=jump, moving=motion, matched=len(common))
        if control == "fixed":
            draw["directions"] = directions(evidence, jump)
        if not common:
            gaps.append(f"frame {frame} has no common traced receiver")
            continue
        if jump:
            check(all(t["history"] == 1 for m in common for t in m.values()), "GI history survived a camera cut")
            resets += 1
        if control == "base":
            accepted = [(m["lite"], m["base"]) for m in common if m["lite"]["lite_field"]]
            draw.update(field=delta(accepted), fallback=len(common)-len(accepted), edges=contrast(accepted))
            edges.extend(draw["edges"])
            if draw["field"]["changed"]:
                changed.add("lite")
            continue
        plan = evidence["guided"]["plan"]
        # The child gather reuses a refused uniform cell. Its zero donor key
        # is shared with ordinary fallback, so keep counts and pixel effects separate.
        stencil = [m for m in common if m[control].get("probe_owned") and
                   all(m[n].get("donor_key") == m[control]["donor_key"] for n in arms)]
        refused = [m for m in common if not any(t.get("probe_owned") for t in m.values())]
        draw["uniform"] = {n: delta([(m[n], m[control]) for m in stencil]) for n in arms}
        draw["refused"] = delta([(m["adaptive"], m[control]) for m in refused])
        draw["even_minus_fixed"] = plan["even_rays"] - evidence[control]["trace"]["rays"]
        if not stencil:
            gaps.append(f"frame {frame} has no common uniform donor")
        if evidence["adaptive"]["trace"]["child_receivers"] and draw["refused"]["changed"]:
            changed.add("adaptive")
        if evidence["spatial"]["filter_changed"] and draw["uniform"]["spatial"]["changed"]:
            changed.add("spatial")
        if plan["shared_blocks"] and plan["cells_with_more_rays"] and draw["uniform"]["guided"]["changed"]:
            changed.add("guided")
            if resets and same >= 3:
                recovered += 1
    gaps.extend(f"no matched {role} response" for role in arms if role not in changed)
    result = dict(draws=draws, gaps=gaps, resets=resets, moving_frames=moving)
    if control == "base":
        if not edges:
            gaps.append("no matched adjacent Lite contrast at a depth boundary")
        else:
            result["boundary"] = dict(samples=len(edges), mean_dark_delta=fmean(e["dark_delta"] for e in edges),
                                      mean_contrast_delta=fmean(e["contrast_delta"] for e in edges))
    else:
        if not moving or not resets or not recovered:
            gaps.append("need motion, a camera cut, fresh GI samples and resumed guidance on a stationary hold")
        result["recovered_frames"] = recovered
        result["reset_checks"] = [dict(frame=d["frame"], matched_receivers=d["matched"],
                                       uniform_probes=d["directions"]["probes"],
                                       fixed_rays=d["directions"]["fixed_rays"],
                                       guided_rays=d["directions"]["measured"]["guided"]["uniform_rays"],
                                       adaptive_extra_rays=d["directions"]["measured"]["adaptive"]["child_rays"])
                                  for d in draws if d.get("reset") and d["matched"]]
    return result


def compare(folder, against, arms):
    roots = (dict(adaptive=folder, fixed=against, spatial=arms[0], guided=arms[1])
             if arms else dict(lite=folder, base=against))
    control = "fixed" if arms else "base"
    settings = {name: inputs(root, name) for name, root in roots.items()}
    common = settings[control][0]
    check(all(value == common for value, _ in settings.values()), "Changed probe control inputs")
    specs, vsm, commit, _, _, grid = common
    identity, observations, comparisons = {}, [], []
    for spec in specs:
        clips = {role: receipts.clip_series(root, spec, commit, vsm, settings[role][1], grid,
                                            probe_identity=identity, probe_role=role)
                 for role, root in roots.items()}
        observations.extend(next(iter(clips.values())))
        comparisons.append(dict(name=spec["name"], **compare_clip(clips, control)))
    gaps = [row["name"] + " " + gap for row in comparisons for gap in row["gaps"]]
    scope = ("Each draw compares the same uniform probe count to a fixed 64 directions per probe before the "
             "screen or hardware split. Guidance can leave directions unused. Adaptive child rays are additional. "
             "Child success and filter changes are draw totals. Matched pixels measure filtered GI on the same "
             "uniform donors and refusals."
             if arms else
             "Filtered GI relative to receiver rays on the native field. Adjacent half-rate depth jumps above "
             "5% measure darker-side change and signed contrast, without an absolute reference for leakage.")
    summary = dict(paired=True, state="incomplete" if gaps else "measured", gaps=gaps, scope=scope)
    return dict(mode="clip", commit=commit, exe_sha256=identity["exe_sha256"], observations=observations,
                comparison=comparisons, **{"probe_pair" if arms else "lite_pair": summary})

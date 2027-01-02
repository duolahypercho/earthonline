"""Check native --light-check portraits with --strand-hair on and off.

From native use python3 -m tools.earth_perf.strand_proof ON OFF --walker 92
--model 39 --slot 0 [--ordered ORDERED] [--also MOTION_ON MOTION_OFF].
ORDERED repeats ON with --no-strand-stacks. No launches or writes.
Exit 2 for invalid pairs, 1 for incomplete coverage, 0 for measured coverage.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

from . import light_receipts as lights
from . import lumen_receipts as lumen
from .light_receipts import FRAMES, count, finite, flag, require


# HeroPeopleFeatures::to_bits. The ordered draw is disabled with strands.
HAIR = (1 << 10) | (1 << 15)
HEAD = (1 << 0) | (1 << 4) | (1 << 5)
SWITCHES = ("--strand-hair", "--no-strand-hair")
STACKS = ("--strand-stacks", "--no-strand-stacks")


def digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def common(run, enabled, ordered=False):
    args = run["common"]
    switch = "--strand-hair" if enabled else "--no-strand-hair"
    require(not run["reference"] and [x for x in args if x in SWITCHES] == [switch]
            and [x for x in args if x in STACKS] == [STACKS[int(ordered)]]
            and [x for x in args if x in ("--strand-depth-order", "--no-strand-depth-order")]
            == ["--strand-depth-order"]
            and all(flag(args, name) for name in ("sync-capture", "devlogs",
                    "people-live-pose", "people-hd-head", "people-hair-hq",
                    "metahuman-actor", "lumen-screen-probes", "lumen-surface-cache")),
            "missing native portrait prerequisites or strand contrast")
    if any("agent_steps" in s for s in run["poses"]):
        require(flag(args, "capture-lock"), "explicit simulation steps need capture lock")
    return [STACKS[0] if arg in STACKS else arg for arg in args if arg not in SWITCHES]


def tile_sample(curve, size):
    require(curve["encoded"] is True and curve["tile_side"] == 8, "missing tiled scalp draw")
    sample = curve["latest_completed"]
    source, age, capacity, tiles, recorded, blended = lumen.counts(
        sample, "source_frame stack_draws_ago tile_capacity tiles recorded blended")
    frame, (w, h) = curve["frame"], size
    # The buffer is asynchronous. Never credit a different pose or a draw
    # before a skipped submission to this one. Its clock is not the TAA clock.
    require(count(frame) and 0 < source < frame and frame - source == age < FRAMES,
            "stale or inconsistent curve tile sample")
    require(capacity == ((w + 7) // 8) * ((h + 7) // 8)
            and 0 < tiles <= min(recorded, capacity) and recorded == blended
            and sample["ordered_fallback"] is False, "empty, overflowing or unblended tile list")
    return dict(issued=frame, **sample)


def transport(shot, gpu, enabled, portrait):
    sample = shot["taa"]["lumen_evidence"]
    require(sample["shot_frame"] == FRAMES and sample["regional"] is False
            and sample["status"] == "recorded", "no saved city-view probe evidence")
    passes = lumen.submissions(sample["draw_submissions"], FRAMES, False)
    require(all(passes[k] == "submitted" for k in ("screen_probes", "surface_cache"))
            and all(gpu[k] is True for k in ("rt_gi", "lumen_screen_probes", "lumen_surface_cache")),
            "missing probe or surface-cache pass")
    support, cache = sample["receivers"], sample["surface_cache"]
    require(all(cache[k] is True for k in ("ready", "observed", "bound"))
            and cache["frames"] == sample["draw_submissions"]["passes"]["surface_cache"]["after"]
            and cache["lifecycle"]["awaiting_sync"] is False
            and support["page_activity"] == cache["lifecycle"]["visibility"]
            and support["shot_frame"] == FRAMES and support["awaiting_sync"] is False
            and count(cache["generation"]) and support["card_generation"] == cache["generation"]
            and count(sample["gi_trace"]) and sample["gi_trace"] > 0
            and support["trace_submissions"]["ray_gi"] == sample["gi_trace"], "stale probe owner")
    hair = gpu["lumen_hair"]
    active = enabled and portrait
    reason = None if active else ("no_current_groom_or_probe_dispatch" if enabled else "strand_hair_disabled")
    require(hair["active"] is active and hair["fallback_reason"] == reason
            and hair["scope"] == "probe_rays_only"
            and hair["representation"] == "visible_hero_four_light_space_slabs",
            f"Expected groom active={active}, fallback={reason}. Got {hair}")
    material = gpu["restir_receivers"]["hair"]
    require(material["owner"] == "material" and material["reason"] == "strand_lobe",
            "hair must use the material strand lobe")
    lanes = cache["counters"]["groom"]
    proof = lumen.groom(lanes, True, passes["screen_trace_gi"] == "submitted")
    queries = sum(lanes[lane]["queries"] for lane in ("screen", "traced"))
    require((queries > 0) == active, "groom rays missing or leaking through a fallback")
    return dict(screen=lanes["screen"], traced=lanes["traced"], material=material,
                fallback=reason, measured=proof["state"] == "measured")


def subject(shot, enabled, size, ordered=False):
    frame, feed = shot["input"].get("frame"), shot["agents"]
    rendering = shot["rendering_at_shot_end"]
    agents, gpu = rendering["agents"], rendering["gpu_passes"]
    actor = agents["metahuman_actor"]
    require(agents["pipeline"] == "full" and agents["fallback_reason"] is None
            and actor["in_city_view"] is True and actor["agents_enabled"] is True
            and all(feed[k] is True for k in ("on", "ready", "sync_capture")), "missing live agent pipeline")
    bits = actor["hero_feature_bits"]
    require(count(bits) and bits & HEAD == HEAD and bits & HAIR == (HAIR if enabled else 0),
            "wrong live head or strand feature bits")
    expected_steps = shot["input"].get("agent_steps", 120)
    require(count(expected_steps) and feed["steps"] == expected_steps and finite(feed["sim_time_s"])
            and math.isclose(feed["sim_time_s"], (600 + expected_steps) / 60, abs_tol=1e-6),
            "wrong held simulation step")
    light = transport(shot, gpu, enabled, frame is not None)
    draws = actor["portrait_draws"]
    require(isinstance(draws, list), "missing portrait draw list")
    if frame is None:
        require("framed" not in shot and all(row["scheduled_strands"] == 0
                and row["encoded"]["measured_scalp"] is False and row["curve_tiles"] is None
                for row in draws), "stale portrait on away view")
        return dict(light=light, identity=None)
    f = shot["framed"]
    slot, walker, model = lumen.counts(f, "portrait_slot walker_id model")
    require(frame["npc"] == f["npc"] == "portrait" and f["found"] is True
            and finite(f["distance_m"]) and f["distance_m"] > 0 and finite(f["side_deg"])
            and f["clear_view"] is True and frame["follow_eyes"] is True
            and slot == frame["portrait_slot"] and shot["blocked_view"] is None
            and shot["eye_inside_building"] is None, "unframed, changed or obstructed subject")
    member = actor["members"][slot]
    up = member["uploaded"]
    require(count(member["model"]) and member["model"] == model and count(up["walker_id"])
            and up["walker_id"] == walker and type(up["morphs"]) is bool
            and up["hd_head"] is True and digest(actor["manifest_sha256"])
            and digest(actor["fit_sha256"]), "cast or live walker identity mismatch")
    hero_slot, index, pose_slot, joints, vertices = lumen.counts(up, "slot agent_index pose_slot joints vertices")
    matches = [d for d in draws if d["slot"] == hero_slot or d["agent_index"] == index]
    require(len(matches) == 1, "missing or ambiguous live mesh")
    draw = matches[0]
    encoded, pose = draw["encoded"], draw["pose_upload"]
    require(draw["model"] == model and joints > 0 and vertices > 0
            and count(encoded["sss_mask_indices"])
            and len(up["position_scale"]) == 4 and all(map(finite, up["position_scale"]))
            and up["position_scale"][3] > 0
            and all(draw[k] == up[k] for k in ("slot", "pose_slot", "agent_index", "position_scale",
                                                "joints", "scheduled_strands"))
            and len(draw["mesh_slice"]) == 4 and all(map(count, draw["mesh_slice"]))
            and draw["mesh_slice"][1] == vertices
            and (draw["reduced_live_mesh"] is True or draw["mesh_slice"][0] == member["base_vertex"])
            and draw["mesh_slice"][3] == index and draw["complete_pose"] is True
            and draw["pose_status"] == "complete" and draw["body_in_frustum"] is True
            and draw["head_in_frustum"] is True and digest(pose["bone_sha256"])
            and (digest(pose["morph_sha256"]) if up["morphs"] else pose["morph_sha256"] is None)
            and encoded["morph_skin"] is True and count(encoded["skin_cloth_indices"])
            and encoded["skin_cloth_indices"] > 0, "missing or inconsistent live skin draw")
    skin = shot["taa"].get("portrait_skin")
    if skin is not None:
        require(skin["model"] == model and skin["slot"] == hero_slot and skin["agent_index"] == index
                and (skin["skin_visible"] is True if encoded["sss_mask_indices"] > 0
                     else skin["skin_visible"] is None), "wrong or occluded skin sample")
    strands = draw["scheduled_strands"]
    require(count(strands) and (strands > 0) == enabled and encoded["measured_scalp"] is enabled
            and (draw["curve_tiles"] is not None) == enabled
            and all(d is draw or d["encoded"]["measured_scalp"] is False for d in draws),
            "strand jobs or measured scalp do not belong to the selected draw")
    if ordered:
        # The measured 16-knot scalp and its depth-order feature use draw_resolved
        # when the stack pipeline is absent. Reject even an idle stack allocation
        # or an overflowing stack sample that happened to request an ordered draw.
        curve = draw["curve_tiles"]
        require(curve == {"encoded": False, "reason": "stack_pipeline_unavailable"}
                and curve["encoded"] is False and all(d is draw or d["curve_tiles"] is None for d in draws),
                "expected ordered scalp with no stack pipeline")
    head = draw["head_world_m"]
    eye = shot["resolved_framed"]["eye"]
    require(len(head) == 3 and all(map(finite, head)) and finite(draw["head_distance_m"])
            and math.isclose(math.dist(head, eye), draw["head_distance_m"], abs_tol=1e-4),
            "inconsistent camera distance")
    return dict(identity=[walker, model, slot, member["name"], member["hair"], actor["manifest_sha256"],
                          actor["fit_sha256"]], position=draw["position_scale"], head=head,
                bone=pose["bone_sha256"], morph=pose["morph_sha256"], features=bits & ~HAIR,
                skin=[index, hero_slot, pose_slot, joints, vertices, encoded["skin_cloth_indices"]],
                depth_tested=skin is not None and skin["skin_visible"] is True,
                depth_eligible=encoded["sss_mask_indices"] > 0, mesh=draw["mesh_slice"],
                distance=draw["head_distance_m"], strands=strands,
                tiles=tile_sample(draw["curve_tiles"], size) if enabled and not ordered else None, light=light)


def same_view(on, off, a, b):
    require(all(a[k] == b[k] for k in ("name", "camera", "time_of_day", "weather", "size", "frame"))
            and on.get("framed") == off.get("framed")
            and on["light_truth"]["sun_drawn"] == off["light_truth"]["sun_drawn"]
            and all(on["agents"][k] == off["agents"][k] for k in ("focus", "steps", "sim_time_s")),
            "mismatched camera, sun, subject or simulation")


def same_subject(selected, control):
    require(selected["light"]["material"] == control["light"]["material"], "material owner changed")
    if selected["identity"] is None:
        require(control["identity"] is None, "different away subjects")
        return
    require(all(selected[k] == control[k] for k in ("identity", "head", "position", "skin", "bone",
            "morph", "features", "distance", "mesh", "depth_tested", "depth_eligible")),
            "live subject, skin, mesh or pose changed between sides")


def scalp_draw(shot):
    """After subject() has proved unique ownership, only the tile receipt may differ."""
    actor = shot["rendering_at_shot_end"]["agents"]["metahuman_actor"]
    member = actor["members"][shot["framed"]["portrait_slot"]]
    draw, = (row for row in actor["portrait_draws"] if row["encoded"]["measured_scalp"] is True)
    return member, {k: value for k, value in draw.items() if k != "curve_tiles"}


def ordered_differences(images, size, crop=None):
    """Compare linear luminance over the head and remaining pixels separately."""
    tiled, disabled, ordered = images
    w, h = size
    require(len(tiled) == len(ordered) == len(disabled) == w*h, "wrong ordered image dimensions")
    # The PFM rows and the head crop below use the same bottom-up indices.
    x0, y0, x1, y1 = crop or (0, 0, 0, 0)
    inside, outside = [0, 0, 0., 0.], [0, 0, 0., 0.]
    off_sum = 0.
    for y in range(h):
        for x in range(w):
            i = y*w + x
            diff = abs(ordered[i] - tiled[i])
            if x0 <= x < x1 and y0 <= y < y1:
                row = inside
                off_sum += abs(ordered[i] - disabled[i])
            else:
                row = outside
            row[0] += 1
            row[1] += diff > 0
            row[2] += diff
            row[3] = max(row[3], diff)

    def region(n, changed, total, peak):
        require(finite(total), "invalid ordered linear difference")
        return dict(pixels=n, changed=changed, mean_abs_cd_m2=total/n if n else None,
                    max_abs_cd_m2=peak if n else None)
    require(finite(off_sum), "invalid ordered control crop")
    return dict(frame=region(w*h, inside[1]+outside[1], inside[2]+outside[2], max(inside[3], outside[3])),
                head=region(*inside), outside_head=region(*outside),
                head_vs_disabled_cd_m2=off_sum/inside[0] if inside[0] else None)


def compare(shots, views, images, expected):
    require(len(shots) == len(views) == len(images) in (2, 3), "incomplete portrait arms")
    on, off = shots[:2]
    a, b = views[:2]
    same_view(on, off, a, b)
    selected = subject(on, True, a["size"])
    control = subject(off, False, b["size"])
    same_subject(selected, control)
    out = dict(name=a["name"], camera=a["camera"], **selected, control=control["light"])
    if len(shots) == 3:
        same_view(on, shots[2], a, views[2])
        ordered = subject(shots[2], True, a["size"], ordered=True)
        same_subject(selected, ordered)
        if selected["identity"] is not None:
            require(scalp_draw(on) == scalp_draw(shots[2]), "ordered groom workload or skin draw changed")
        out["ordered"] = dict(light=ordered["light"], strands=ordered.get("strands"),
                              route="ordered_without_stacks" if ordered["identity"] else "away")
    if selected["identity"] is None:
        if "ordered" in out:
            out["ordered"]["difference"] = ordered_differences(images, a["size"])
        return out
    require(all(v is None or v == found for v, found in zip(expected, selected["identity"])),
            "wrong walker, model or cast slot")
    sun = on["light_truth"]["sun_drawn"]
    azimuth, altitude = (math.radians(sun[k]) for k in ("azimuth_deg", "altitude_deg"))
    require(0 < altitude <= math.pi/2 and math.isfinite(azimuth), "missing daylight")
    yaw, pitch, fov = a["camera"][3:]
    dot = (math.cos(pitch) * math.cos(altitude) * math.cos(yaw - azimuth)
           + math.sin(pitch) * math.sin(altitude))
    # Eye framing centres the image just below the live eye midpoint. A
    # fixed physical crop follows that aim as the field of view changes.
    w, h = a["size"]
    require(0 < fov < 180 and selected["distance"] > 0, "invalid head projection")
    radius = math.ceil(0.15 * h / (2 * math.tan(math.radians(fov/2)) * selected["distance"]))
    first, second = images[:2]
    require(len(first) == len(second) == w*h, "wrong paired image dimensions")
    x0, x1 = max(0, w//2-radius), min(w, w//2+radius)
    y0, y1 = max(0, h//2-radius), min(h, h//2+radius)
    if "ordered" in out:
        out["ordered"]["difference"] = ordered_differences(images, a["size"], (x0, y0, x1, y1))
    offsets = (y*w + x for y in range(y0, y1) for x in range(x0, x1))
    delta = [abs(first[i] - second[i]) for i in offsets]
    require(delta and all(map(finite, delta)), "invalid linear-light crop")
    return dict(**out, head_crop_difference_cd_m2=sum(delta)/len(delta),
                view_dot_sun=dot, steps=on["agents"]["steps"],
                framing={k: on["framed"][k] for k in ("side_deg", "distance_m")})


def pair(enabled, disabled, expected, ordered=None):
    runs = [lights.plan(Path(path)) for path in (enabled, disabled)]
    left, right = runs
    keys = ("commit", "poses", "settings", "requested")
    require(common(left, True) == common(right, False) and all(left[k] == right[k] for k in keys),
            "mismatched portrait release inputs")
    if ordered is not None:
        third = lights.plan(Path(ordered))
        require(common(left, True) == common(third, True, ordered=True)
                and all(left[k] == third[k] for k in keys)
                and third["controls"] == [STACKS[1] if x == STACKS[0] else x for x in left["controls"]],
                "mismatched ordered release inputs")
        runs.append(third)
    previous = [0] * len(runs)
    results = []
    previous_tile = 0
    binaries = set()
    for i, spec in enumerate(left["poses"]):
        shots, views, images = [], [], []
        try:
            for side, run in enumerate(runs):
                view, y = lights.pose(run, i)
                require(view["frame"] >= previous[side]+FRAMES, "reused frame window")
                previous[side] = view["frame"]
                shot = json.loads((run["folder"] / (spec["name"] + ".json")).read_bytes())
                build = shot["build"]
                require(shot["mode"] == "shots" and build["profile"] == "release"
                        and build["commit"] == build["checkout_commit"] == run["commit"]
                        and build["checkout_changed_tracked_files"] == 0 and digest(build["exe_sha256"])
                        and flag(shot["command_line"], "strand-hair") is (side != 1)
                        and flag(shot["command_line"], "strand-stacks") is (side != 2)
                        and flag(shot["command_line"], "strand-depth-order") is True,
                        "wrong executable, revision or strand control")
                binaries.add(build["exe_sha256"])
                shots.append(shot)
                views.append(view)
                images.append(y)
            result = compare(shots, views, images, expected)
            if result["identity"] is not None:
                require(result["tiles"]["source_frame"] > previous_tile, "reused earlier pose tile sample")
                previous_tile = result["tiles"]["issued"]
            results.append(result)
        except (KeyError, TypeError, ValueError, IndexError, OSError, EOFError, AttributeError) as exc:
            raise ValueError(f'{spec["name"]}: {exc}') from exc
    require(len(binaries) == 1, "mixed portrait executables")
    if ordered is not None:
        require(all(run.get("defaults") == left.get("defaults") for run in runs),
                "different native play defaults across ordered arms")
    return dict(commit=left["commit"], binary=binaries.pop(), poses=results)


def coverage(runs):
    require(len({run["commit"] for run in runs}) == 1, "mixed release revisions")
    rows = [p for run in runs for p in run["poses"]]
    people = [p for p in rows if p["identity"] is not None]
    require(bool(people) and all(p["identity"] == people[0]["identity"] for p in people),
            "missing or changed portrait identity")
    measured = [p for p in people if p["light"]["measured"] and p["head_crop_difference_cd_m2"] > 0]
    motion = any(a["steps"] != b["steps"] and a["framing"] == b["framing"] and a["bone"] != b["bone"]
                 for a in measured for b in measured)
    distance = any(a["distance"] < 6 < b["distance"] and a["steps"] == b["steps"]
                   and a["framing"]["side_deg"] == b["framing"]["side_deg"]
                   and a["strands"] > b["strands"] for a in measured for b in measured)
    checks = dict(away_fallback=len(rows) > len(people),
                  visible_skin=any(p["depth_tested"] for p in people)
                  and all(not p["depth_eligible"] or p["depth_tested"] for p in people),
                  changed_probe_radiance=all(p["light"]["measured"] for p in people),
                  changed_head_crop=all(p["head_crop_difference_cd_m2"] > 0 for p in people),
                  changed_live_pose=motion, reduced_at_distance=distance,
                  backlight=any(p["view_dot_sun"] > 0 for p in measured)
                  and any(p["view_dot_sun"] < 0 for p in measured))
    scope = ["Tiles are the latest completed sample within each fixed view.",
             "Skin visibility is a depth query. Crop differences include other light changes.",
             "Probe counts measure four-slab transmission before composition, not individual fibres.",
             "Distinct held poses do not measure temporal stability between frames."]
    if any("ordered" in row for row in rows):
        primary = runs[0]["poses"]
        require(all("ordered" in row for row in primary), "partial ordered comparison")
        active = [row["ordered"] for row in primary if row["identity"] is not None]
        checks.update(ordered_away=len(primary) > len(active),
                      ordered_probe_radiance=bool(active) and all(o["light"]["measured"] for o in active),
                      ordered_head_change=bool(active) and all(
                          o["difference"]["head_vs_disabled_cd_m2"] > 0 for o in active))
        scope.extend([
            "Ordered checks apply to the primary capture only. The measured scalp, depth-order bit and "
            "absent stack pipeline identify the ordered path. Shots lack a separate ordered draw counter.",
            "Ordered differences compare tiled and ordered scene PFM luminance in cd/m². "
            "The head_vs_disabled field compares ordered and hair off. Neither isolates fibres or tests RGB parity.",
        ])
    return dict(commit=runs[0]["commit"], checks=checks,
                missing=[k for k, ok in checks.items() if not ok], runs=runs, scope=scope)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on")
    parser.add_argument("off")
    parser.add_argument("--also", nargs=2, action="append", default=[], metavar=("ON", "OFF"))
    parser.add_argument("--ordered", help="match the primary ON with --no-strand-stacks")
    for key in ("walker", "model", "slot"):
        parser.add_argument("--"+key, type=int)
    args = parser.parse_args(argv)
    try:
        expected = (args.walker, args.model, args.slot)
        runs = [pair(args.on, args.off, expected, args.ordered)]
        runs.extend(pair(a, b, expected) for a, b in args.also)
        report = coverage(runs)
        print(json.dumps(report, allow_nan=False, indent=2))
        return 1 if report["missing"] else 0
    except (OSError, ValueError, IndexError, TypeError, KeyError, EOFError, OverflowError, AttributeError) as exc:
        print(f"Invalid strand receipts: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

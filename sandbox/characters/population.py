"""Check native moving-crowd clips and write population.json and population.md.

From the repository root:
    python -B sandbox/characters/population.py --plan /private/population.clips.json
    python -B sandbox/characters/population.py /private/run-01 --plan /private/population.clips.json

Use --reduced-world for memory-limited street captures. The report names
the omitted world features and compares only matching runs. Lighting,
animation, camera, resolution and instrumentation checks still apply.
Use --require-portrait for the fitted, varied, live-motion crowd profile.

The plan is optional when reading a run. A failed run still produces a report
with its measured counts and the reasons it cannot support a comparison.
"""

import argparse
import json
import math
import re
from pathlib import Path


LOADS = (10, 50, 100, 500)
WINDOW = range(16, 48)
N = len(WINDOW)
MOTION_FLAGS = (
    "--people-shading", "--people-bounce", "--people-capsules", "--people-lamps",
    "--people-motion", "--people-idles", "--people-gait", "--npc-hero-gait",
)
REQUIRED = (
    "--play-look", "--clip", "--no-dynamic-res", "--no-crowd", "--no-npc-life",
    "--no-deck-walkers", "--sync-capture", "--capture-lock", "--metahuman-actor",
    "--metahuman-fit", "--metahuman-crowd", *MOTION_FLAGS,
)
PORTRAIT_FLAGS = (
    "--npc-hero", "--npc-live-motion", "--npc-realism", "--people-portrait",
    "--people-wardrobe", "--human-proportions", "--resident-variants",
    "--people-hd-head", "--people-sss", "--people-eyes", "--people-eye-chart",
    "--people-live-pose", "--people-hair-hq", "--strand-hair", "--strand-depth-order",
    "--people-morphs", "--people-wrinkles", "--people-inset-shadows", "--hero-probe",
)
# HeroPeopleFeatures::to_bits: the play mask and the opted-in strand,
# shadow, optics, wardrobe and portrait features. Portrait DOF is optional.
PORTRAIT_BITS = 0x3EDBF
# Keep the normal profile strict. This opt-in list covers city content
# and its loading schedule only. It cannot remove a character or lighting pass.
WORLD_FLAGS = frozenset({
    "--no-structures", "--no-golden-gate-park-all", "--no-dolores-park",
    "--no-grove-trees", "--no-lawn-blades", "--no-beaver-house",
    "--no-gas-station", "--no-enterable-houses", "--no-supermarket",
    "--no-subway", "--no-subway-art", "--no-vehicle-occupants",
})
LOADING_FLAGS = frozenset({
    "--no-load-tile-hold", "--no-lawn-mask-threads", "--no-pipeline-threads",
})
SCENE = ("time_of_day", "day_of_year", "weather", "world_time_s")
TIME_LABELS = {
    "cpu_update_to_submit_ms": "Renderer CPU",
    "frame_work_to_submit_ms": "Work to submit",
    "frame_service_to_submit_ms": "Service to submit",
    "gpu_backpressure_wait_ms": "GPU backpressure wait",
    "delayed_start_ms": "Start delay",
    "submit_interval_ms": "Paced submit interval",
    "simulation_step_cpu_ms": "Simulation worker time",
    "simulation_step_wall_ms": "Simulation wall time",
    "agent_pump_ms": "Agent pump",
    "agent_feed_catchup_ms": "Feed wait",
    "feed_build_ms": "Accepted feed build",
    "live_pose_batch_ms": "Live pose batch",
    "gpu_ms": "GPU cull through post",
}
MEMORY = {
    "process": ("resident", "peak_resident", "private_bytes_or_physical_footprint"),
    "gpu": ("wgpu_allocated", "wgpu_reserved", "city_renderer_buffers_and_textures",
            "agent_buffers_and_textures", "of_which_high_detail_actor_buffers_and_textures"),
}


def name(load):
    return f"residents-{load:03}"


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def count(value):
    return type(value) is int and value >= 0


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def unique(pairs):
        data = dict(pairs)
        check(len(data) == len(pairs), f"{path.name} has duplicate JSON keys")
        return data

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
                      parse_constant=lambda token: check(False, f"invalid number {token}"))


def scene(data):
    return {key: data.get(key) for key in SCENE}


def validate_plan(clips):
    """Return the common path and environment for comparison with the sidecars."""
    check(isinstance(clips, list) and len(clips) == len(LOADS), "expected four population clips")
    common = None
    for load, clip in zip(LOADS, clips):
        label = name(load)
        check(isinstance(clip, dict) and clip.get("name") == label, f"expected {label}")
        for key in ("walker_cap", "walker_pool"):
            check(count(clip.get(key)) and clip[key] == load, f"{label} requires {key} {load}")
        check(all(number(clip.get(k)) and clip[k] == 1 for k in ("seconds", "fps")),
              f"{label} requires 1 s at 1 written fps")
        check(set(clip) == {*SCENE, "sky", "name", "walker_cap", "walker_pool", "fov", "keys", "seconds", "fps"},
              f"{label} has missing or uncontrolled fields")
        check(number(clip["time_of_day"]) and clip["time_of_day"] < 24 and
              number(clip["day_of_year"]) and 1 <= clip["day_of_year"] <= 365 and
              number(clip["world_time_s"]) and clip["world_time_s"] <= 1e9 and
              clip["weather"] == "clear" and clip["sky"] in ("cloudless", "cirrus", "fair_cumulus") and
              number(clip["fov"]) and 0 < clip["fov"] < 180, f"{label} has invalid scene settings")
        keys = clip["keys"]
        check(isinstance(keys, list) and len(keys) >= 2, f"{label} needs at least two camera keys")
        previous = -1
        for key in keys:
            check(isinstance(key, dict) and set(key) == {"t", "eye", "look_at"} and
                  number(key["t"]) and key["t"] > previous, f"{label} requires increasing key times")
            for point in (key["eye"], key["look_at"]):
                check(isinstance(point, list) and len(point) == 3 and
                      all(type(x) in (int, float) and math.isfinite(x) for x in point),
                      f"{label} needs finite 3D coordinates")
            check(key["eye"] != key["look_at"], f"{label} has a zero camera direction")
            previous = key["t"]
        check(keys[0]["t"] == 0 and previous == 1 and any(k["eye"] != keys[0]["eye"] for k in keys),
              f"{label} needs a moving camera from 0 to 1 s")
        path = dict(scene(clip), sky_state_input=clip["sky"], fov_deg=clip["fov"], keys=keys)
        check(common is None or common == path, f"{label} changes the view or environment")
        common = path
    return common


def summary(values, expected=N, integer=False):
    """Match eo-app's rounded zero-based percentile index, including its upper median."""
    valid = count if integer else number
    if not isinstance(values, list) or len(values) != expected or not all(map(valid, values)):
        return None
    ordered = sorted(values)
    result = {f"p{p}": ordered[math.floor(p / 100 * (expected - 1) + 0.5)] for p in (50, 95, 99)}
    return dict(result, min=ordered[0], max=ordered[-1], n=expected)


# These changes remove most background geometry for a memory-constrained
# test. Never admit them under the play or reduced-world profile. All
# character, street, temporal and lighting gates still apply.
STREET_ONLY = frozenset({
    "--no-kit", "--no-models", "--no-landmarks", "--no-landmarks2",
    "--no-water", "--no-farshore", "--no-cc0-4k",
})


MESH_DECALS_OFF = "--no-decals-by-cause"
STREET_MEMORY = {
    "vegetation": frozenset({
        "--no-tree-impostors", "--no-arbor", "--no-photoreal-trees", "--no-ground-plants",
    }),
    "props": frozenset({"--no-props", "--no-tree-impostors"}),
}


def world_profile(flags, reduced_world, errors, street_only=False, street_no_mesh_decals=False,
                  street_memory=None):
    other = [flag for flag in flags if flag.startswith("--no-") and flag not in REQUIRED]
    extra = set(other)
    world = extra & (WORLD_FLAGS | STREET_ONLY)
    loading = LOADING_FLAGS
    if street_memory:
        required = STREET_ONLY | {MESH_DECALS_OFF} | STREET_MEMORY[street_memory]
        world |= extra & required
        if street_memory == "vegetation":
            world |= extra & {"--no-street-props-4k"}
        loading |= {"--no-audio"}
        invalid = (reduced_world or street_only or street_no_mesh_decals
                   or not required.issubset(world)
                   or bool(extra - world - loading) or "--cc0-res" in flags)
    elif street_only or street_no_mesh_decals:
        if street_no_mesh_decals:
            world |= extra & {MESH_DECALS_OFF}
        invalid = (reduced_world or (street_only and street_no_mesh_decals)
                   or (street_no_mesh_decals and MESH_DECALS_OFF not in world)
                   or not STREET_ONLY.issubset(world)
                   or bool(extra - world - LOADING_FLAGS) or "--cc0-res" in flags)
    elif reduced_world:
        invalid = not world or bool(extra - WORLD_FLAGS - LOADING_FLAGS)
    else:
        invalid = bool(other)
    if invalid or any(flag in flags for flag in ("--crowd", "--npc-life", "--dynamic-res", "--quality")):
        errors.append("conflicting or reduced play-look settings " + " ".join(other))
    if len(extra) != len(other) or any("--" + f[5:] in flags for f in extra):
        errors.append("repeated or contradictory world switches")
    # Record the exact non-path controls. A different streaming radius or
    # restored feature between clip launches invalidates the comparison.
    setup = {}
    for name in ("--stream-radius", "--kit-threads", "--stream-threads", "--ground-scale", "--height-scale"):
        if name in flags:
            value = float(flags[flags.index(name) + 1])
            if not (flags.count(name) == 1 and math.isfinite(value) and value > 0):
                errors.append(f"invalid world control {name}")
            else:
                setup[name] = value
    return {
        "profile": ("street without props" if street_memory == "props"
                    else "street with reduced vegetation" if street_memory == "vegetation"
                    else "street without mesh decals" if street_no_mesh_decals else "street only" if street_only
                    else "reduced world" if reduced_world else "play look"),
        "omitted": sorted(world), "loading": sorted(extra & loading),
        "setup": setup, "switches": [s for s in flags if s.startswith("--")],
    }


def controls(data, load, plan, errors, reduced_world=False, require_portrait=False,
             street_only=False, street_no_mesh_decals=False, street_memory=None):
    build = data["build"]
    switches = data["switches"]
    agents = data["agents"]
    settled = data["settle_at_start"]
    render = data["rendering_at_clip_end"]
    pipeline = render["agents"]
    actor = pipeline["metahuman_actor"]
    residents = pipeline["metahuman_crowd"]
    crowd = data["crowd"]
    sequence = data["sequence"]
    flags = data["command_line"]
    path = dict(scene(data), sky_state_input=data["sky_state_input"], fov_deg=sequence["fov_deg"],
                keys=sequence["keys"])
    portrait = require_portrait or "--resident-variants" in flags
    required = REQUIRED + PORTRAIT_FLAGS if portrait else REQUIRED
    missing = [flag for flag in required if flags.count(flag) != 1]
    if missing:
        errors.append("missing or repeated launch flags " + " ".join(missing))
    for flag, expected in (("--render-scale", 1), ("--resident-seed", 42)):
        if flags.count(flag) != 1 or float(flags[flags.index(flag) + 1]) != expected:
            errors.append(f"expected {flag} {expected}")
    world = world_profile(flags, reduced_world, errors, street_only, street_no_mesh_decals, street_memory)
    if "--no-crowd" in flags and any(flags.index(f) < flags.index("--no-crowd") for f in MOTION_FLAGS if f in flags):
        errors.append("restore individual lighting and motion switches after --no-crowd")
    if portrait:
        if not all(source.get(key) is True for source in (switches, pipeline)
                   for key in ("npc_live_motion", "npc_realism")):
            errors.append("live motion and realism are not confirmed by launch and runtime status")
        bits = actor.get("hero_feature_bits")
        if not count(bits) or bits & PORTRAIT_BITS != PORTRAIT_BITS:
            errors.append("incomplete portrait rendering features")
        if not isinstance(pipeline.get("people_wardrobe_upload"), dict):
            errors.append("missing hero wardrobe pass")
        if any(s in flags for s in ("--npc-living", "--npc-behavior", "--npc-stories", "--npc-llm-mind")):
            errors.append("scheduled or behavior populations can enter the pedestrian bubble")
    for label, ok in (
        ("wrong clip", data["mode"] == "clip" and data["name"] == name(load)),
        ("wrong resolution", (data["width"], data["height"]) == (1920, 1080)),
        ("debug or unidentified executable", build["profile"] == "release" and
         re.fullmatch("[a-fA-F0-9]{64}", build.get("exe_sha256") or "")),
        ("unverified play look", switches["play_look"] is True and switches["agents"] is True and
         switches["people_motions"] is True and switches["ground_plan_scale"] == 1 and
         switches["look_digest"] and data.get("look_debug") is None),
        ("wrong clip schedule", (sequence["seconds"], sequence["sim_fps"], sequence["written_fps"],
                                sequence["written_frames"]) == (1, 60, 1, 2) and
         [frame["sim_frame"] for frame in data["frames"]] == [0, 60]),
        ("camera or environment differs from plan", plan is None or path == plan),
        ("unsettled scene", settled["settled"] is True and settled["stale_left"] == 0 and
         settled["lock"]["locked"] is True and settled["lock"]["flushed"] is True),
        ("unsynchronized simulation", agents["ready"] is True and agents["sync_capture"] is True and
         agents["feed_late_steps"] == 0),
        ("missing MetaHuman source", agents["people_drawable"] is True and agents["people_source"] == "metahuman"
         and agents["people_fallback"] is None),
        ("inactive or compact agent pipeline", pipeline["pipeline"] == "full" and
         pipeline["fallback_reason"] is None and render["planet"] is None),
        ("missing fitted actor or resident collection", actor["fit_sha256"] and actor["agents_enabled"] is True
         and actor["manifest_sha256"] and residents["manifest_sha256"] and residents["members"]),
        # people_hero::HeroPeopleFeatures::to_bits, for the play tier's NPC_HERO_MASK.
        ("inactive play-look hero features", count(actor["hero_feature_bits"]) and
         actor["hero_feature_bits"] & 0x9bf == 0x9bf),
        ("missing attached GPU pass status", isinstance(render["gpu_passes"], dict) and render["gpu_passes"]),
        ("wrong population request", crowd["walker_pool"] == crowd["walker_cap"] == load),
        ("dynamic resolution", crowd["dynamic_resolution"] is False),
        ("timed readbacks", crowd["readbacks_before_the_last_measured_frame"] == 0),
    ):
        if not ok:
            errors.append(label)
    adapter = crowd["adapter"]
    check(isinstance(adapter, dict) and adapter.get("name") and adapter.get("backend"),
          "missing device identification")
    return {
        "world": world,
        "executable_sha256": build["exe_sha256"], "build_commit": build["commit"],
        "look_digest": switches["look_digest"], "camera": path, "adapter": adapter,
        "gpu_passes": render["gpu_passes"], "agent_pipeline": pipeline["pipeline"],
        "hero_feature_bits": actor["hero_feature_bits"],
        "portrait_profile": portrait,
        "live_motion": pipeline.get("npc_live_motion"),
        "realism": pipeline.get("npc_realism"),
        "wardrobe_pass_attached": pipeline.get("people_wardrobe_upload") is not None,
        "actor_manifest": actor["manifest_sha256"], "fit_sha256": actor["fit_sha256"],
        "crowd_manifest": residents["manifest_sha256"],
        "resident_seed": int(flags[flags.index("--resident-seed") + 1]) if "--resident-seed" in flags else None,
        "size": [data["width"], data["height"]],
        "capture_lock_digest": settled["lock"]["pack_digest"],
    }


def timings(crowd, load, errors):
    rows = crowd["measured_frames"]
    measured = crowd["measured_population"]
    stats = {key: summary([row.get(key) for row in rows]) for key in TIME_LABELS}
    population = {key: summary([row.get(key) for row in rows], integer=True)
                  for key in ("simulated_walkers", "feed_walker_slots", "active_high_detail_poses")}
    if [row.get("frame") for row in rows] != list(WINDOW):
        errors.append("expected exactly frames 16 through 47")
    for key, flag in (("simulated_walkers", "all_frames_exact_sim_population"),
                      ("feed_walker_slots", "all_frames_exact_walker_slots")):
        metric = population[key]
        if not metric or metric["min"] != load or metric["max"] != load or measured.get(flag) is not True:
            errors.append(f"{key} differs from {load}")
    for key in ("simulation_step", "feed_publication"):
        ids = [r.get(key) for r in rows]
        if not all(count(i) and i > 0 for i in ids) or any(b != a + 1 for a, b in zip(ids, ids[1:])):
            errors.append(f"nonconsecutive {key}")
    if measured.get("advanced_one_fixed_step_per_sample") is not True:
        errors.append("fixed-step receipt failed")
    simulated = population["simulated_walkers"]
    if simulated and (measured.get("simulated_walkers_min"), measured.get("simulated_walkers_max")) != (
            simulated["min"], simulated["max"]):
        errors.append("simulation range disagrees with native receipt")
    if not population["active_high_detail_poses"] or not population["active_high_detail_poses"]["max"]:
        errors.append("missing or zero live pose uploads")
    elif population["active_high_detail_poses"]["max"] > min(12, load):
        errors.append("high detail pose uploads exceed the play budget or the walker population")
    if stats["frame_service_to_submit_ms"] and stats["delayed_start_ms"]:
        # Only differences within the measured block. Frame 15 is warmup.
        submitted = [r["delayed_start_ms"] + r["frame_service_to_submit_ms"] for r in rows]
        stats["submit_interval_ms"] = summary([1000 / 60 + b - a for a, b in zip(submitted, submitted[1:])], N - 1)
    if stats["frame_work_to_submit_ms"] and stats["gpu_backpressure_wait_ms"] and stats["frame_service_to_submit_ms"]:
        if any(not math.isclose(r["frame_work_to_submit_ms"] + r["gpu_backpressure_wait_ms"],
                                r["frame_service_to_submit_ms"], abs_tol=1e-8) for r in rows):
            errors.append("service time differs from work plus backpressure")
    if stats["feed_build_ms"] and stats["live_pose_batch_ms"] and any(
            r["live_pose_batch_ms"] > r["feed_build_ms"] for r in rows):
        errors.append("live pose batch exceeds its enclosing feed build")
    timing = crowd.get("timing") or {}
    if crowd.get("timestamps_supported") is not True or timing.get("mode") != "moving simulation and clip camera, readback excluded":
        errors.append("missing moving GPU timestamps")
    if timing.get("samples") != N or timing.get("warmup") != WINDOW.start:
        errors.append("wrong native timing window")
    for key in ("cpu_update_to_submit_ms", "gpu_ms"):
        stats[key] = summary(timing.get(key))
        native = timing.get(key.removesuffix("_ms") + "_summary_ms", {})
        if stats[key] and any(native.get("median" if k == "p50" else k) != v for k, v in stats[key].items()):
            errors.append(f"{key} disagrees with native summary")
    if stats["cpu_update_to_submit_ms"] and stats["frame_work_to_submit_ms"] and any(
            cpu > row["frame_work_to_submit_ms"] for cpu, row in zip(timing["cpu_update_to_submit_ms"], rows)):
        errors.append("renderer CPU time exceeds its enclosing frame work")
    for key, stat in stats.items():
        if stat is None:
            errors.append(f"missing or invalid {key} samples")
        elif key in ("cpu_update_to_submit_ms", "gpu_ms", "frame_work_to_submit_ms", "frame_service_to_submit_ms",
                     "simulation_step_wall_ms", "feed_build_ms", "submit_interval_ms") and stat["min"] == 0:
            errors.append(f"zero {key} sample")
        elif key == "live_pose_batch_ms" and stat["max"] == 0:
            errors.append("zero live pose evaluation throughout the window")
    passes = timing.get("pass_names") or []
    serial = timing.get("gpu_serial_ms") or []
    shares = None
    if (passes and isinstance(passes, list) and all(isinstance(p, str) and p for p in passes)
            and len(set(passes)) == len(passes) and len(serial) == N and stats["gpu_ms"] and
            all(len(r) == len(passes) and all(map(number, r)) and math.isclose(math.fsum(r), total, abs_tol=1e-8)
                for r, total in zip(serial, timing["gpu_ms"]))):
        shares = {key: summary(list(values)) for key, values in zip(passes, zip(*serial))}
    else:
        errors.append("GPU serial passes do not reconcile with frame timestamps")
    return {"frames": len(rows), "population": population, "timing_ms": stats, "gpu_serial_ms": shares,
            "readbacks_before_last_sample": crowd.get("readbacks_before_the_last_measured_frame")}


DEPTH_METHOD = "post-submit opaque replay against one-ULP-lowered final Depth32Float"


def depth_receipt(coverage, errors, required):
    evidence = (coverage or {}).get("opaque_depth_visibility")
    if evidence is None:
        if required:
            errors.append("missing opaque camera depth receipt")
        return None

    def unique_keys(field):
        values = evidence[field]
        check(isinstance(values, list) and all(count(k) for k in values)
              and len(set(values)) == len(values), "invalid depth keys in " + field)
        return set(values)

    tested = unique_keys("tested_walker_keys")
    ordinary = unique_keys("ordinary_visible_keys")
    hero = unique_keys("hero_visible_keys")
    visible = unique_keys("visible_walker_keys")
    queries = evidence["queries"]
    submitted = set(coverage["walker_keys"])
    if (evidence["method"] != DEPTH_METHOD or evidence["viewport"] != [1920, 1080]
            or not count(queries) or queries < len(tested) or bool(queries) != bool(tested)
            or not count(evidence["tested_opaque_walkers"]) or not count(evidence["visible_opaque_walkers"])
            or len(tested) != evidence["tested_opaque_walkers"] or len(visible) != evidence["visible_opaque_walkers"]
            or not ordinary <= set(coverage["indirect_walker_keys"])
            or not hero <= set(coverage["hero_walker_keys"])
            or ordinary | hero != visible or not visible <= tested <= submitted):
        errors.append("opaque camera depth receipt disagrees with queries or camera submissions")
    if required and not tested:
        errors.append("no opaque walkers tested at frame 47")
    return {"tested": len(tested), "visible": len(visible), "ordinary": len(ordinary), "hero": len(hero),
            "untested": len(submitted - tested), "queries": queries}


def receipt(crowd, load, errors, require_depth=False):
    sample = crowd["measured_frame_draw_and_identity_receipt"]
    identities = sample["identity_counts"]
    walkers = sample["walkers"]
    keys = {w["id"] for w in walkers}
    variants = {(w["model"], w["color"] & 0xffffff) for w in walkers}
    outfits = {~color & 0xffffff for _, color in variants} - {0}
    if (sample["frame"] != WINDOW.stop - 1 or sample["exact"] is not True or
            sample["shortfall"] != 0 or sample["truncated"] != 0 or
            sample["uploaded_instances"] < len(keys) or sample["feed_instances"] < len(keys) or
            any(sample[k] != load for k in ("requested", "available", "selected", "walker_slots", "active")) or
            len(walkers) != len(keys) or len(keys) != identities["uploaded_walker_keys"] or
            len(keys) != load or not all(count(w["id"]) and count(w["model"]) and
            count(w["color"]) and w["color"] <= 0xffffffff and number(w["scale"]) and w["scale"] > 0 for w in walkers)):
        errors.append("last measured frame has missing, duplicate or unuploaded walkers")
    if identities["model_and_palette_variants"] != len(variants):
        errors.append("model and palette count differs from the upload")
    dna, fits = identities["verified_source_heads"], identities["fitted_heads"]
    if not (count(dna) and count(fits) and 0 < dna <= fits <= len({m for m, _ in variants})
            and identities["walkers_without_source_receipt"] == 0):
        errors.append("incomplete or inconsistent source DNA and fitted heads")
    gpu = sample["gpu"]
    indirect = gpu["camera_nonempty_agent_indirect_draws"]
    direct = gpu.get("hero_camera_direct_draw_calls")
    total = gpu.get("people_camera_color_geometry_draws_excluding_strands")
    if (not direct or not count(total) or not total or
            not all(count(n) for n in (*indirect.values(), *direct.values())) or total != (
            indirect["people_opaque"] + indirect["people_transparent"] +
            direct["forward_indexed"] + direct["post_indexed"])):
        errors.append("missing or inconsistent camera colour commands")
    strands = gpu.get("strand_color_draw_calls")
    color_total = None
    if strands is not None:
        if not all(count(strands[k]) for k in ("core", "fringe", "resolved")) or type(strands["stacks"]) is not bool:
            errors.append("invalid strand draw counts")
        elif not strands["stacks"] and count(total):
            color_total = total + strands["core"] + strands["fringe"] + strands["resolved"]
    if require_depth and color_total is None:
        errors.append("missing strand draw counts or unsupported stacked scalp pass")
    if gpu["hero_instances"] != crowd["measured_frames"][-1]["active_high_detail_poses"]:
        errors.append("last frame hero upload count differs from its sample")
    coverage = gpu.get("camera_walker_submissions")
    visible = None
    if coverage:
        ordinary = coverage["indirect_walker_keys"]
        hero = coverage["hero_walker_keys"]
        union = set(ordinary) | set(hero)
        visible = coverage["unique_walkers"]
        if (any(not isinstance(group, list) or not all(count(k) for k in group) or len(set(group)) != len(group)
                for group in (ordinary, hero, coverage["walker_keys"])) or not count(visible) or
                not union <= keys or set(coverage["walker_keys"]) != union or
                len(union) != visible or not visible or len(ordinary) > gpu["camera_cull_people_instances"] or
                len(hero) > gpu["hero_instances"] or len(hero) > direct["forward_indexed"] + direct["post_indexed"]):
            errors.append("camera walker keys disagree with the upload or drawing paths")
    else:
        errors.append("missing per-walker camera submission receipt")
    if gpu["hero_instances"] and coverage and not coverage["hero_walker_keys"]:
        errors.append("active hero uploads without a walker colour submission at frame 47")
    return {
        "frame": sample["frame"], "active": sample["active"], "shortfall": sample["shortfall"],
        "identity_counts": dict(identities, distinct_models=len({m for m, _ in variants}),
                                wardrobe_codes=len(outfits)),
        "opaque_camera_depth": depth_receipt(coverage, errors, require_depth),
        "camera_submitted_unique_walkers": visible, "pixel_visible_walkers": None,
        "camera_people_instances": gpu["camera_cull_people_instances"],
        "hero_uploads": gpu["hero_instances"], "camera_indirect_draws": indirect,
        "hero_camera_walkers": len(coverage["hero_walker_keys"]) if coverage else None,
        "hero_direct_draws": direct, "people_color_commands_excluding_strands": total,
        "strand_color_draws": strands, "people_color_commands": color_total,
    }


def report(data, load, plan=None, *, reduced_world=False, require_portrait=False,
           street_only=False, street_no_mesh_decals=False, require_depth=False, street_memory=None):
    errors = []
    result = {"requested": load, "errors": errors}
    check(isinstance(data, dict), "expected a native sidecar object")
    crowd = data.get("crowd") or {}
    for field, parse in (
        ("controls", lambda: controls(data, load, plan, errors, reduced_world, require_portrait,
                                      street_only, street_no_mesh_decals, street_memory)),
        ("metrics", lambda: timings(crowd, load, errors)),
        ("receipt", lambda: receipt(crowd, load, errors, require_depth)),
        ("memory_bytes", lambda: crowd["memory_bytes"]),
    ):
        try:
            result[field] = parse()
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            errors.append(f"invalid {field} ({exc})")
            result[field] = None
    memory = result["memory_bytes"]
    if not isinstance(memory, dict):
        errors.append("missing memory evidence")
        result["memory_bytes"] = None
        return result
    for point in ("before_clip", "after_clip"):
        groups = memory.get(point)
        if not isinstance(groups, dict) or any(not isinstance(groups.get(g), dict) for g in MEMORY):
            errors.append(f"missing {point} memory evidence")
            result["memory_bytes"] = None
            break
        for group, keys in MEMORY.items():
            values = groups.get(group) or {}
            if any(key not in values or (values[key] is not None and not count(values[key])) for key in keys):
                errors.append(f"invalid {point} {group} memory")
        gpu = groups.get("gpu") or {}
        hero = gpu.get(MEMORY["gpu"][-1])
        agents = gpu.get("agent_buffers_and_textures")
        if not (count(hero) and count(agents) and 0 < hero <= agents):
            errors.append(f"missing or inconsistent {point} agent memory")
        process = groups["process"]
        if not (count(process.get("resident")) and count(process.get("peak_resident")) and
                0 < process["resident"] <= process["peak_resident"]):
            errors.append(f"missing or inconsistent {point} process memory")
    return result


def compare(rows):
    controls = [r.get("controls") for r in rows]
    matched = all(controls) and all(c == controls[0] for c in controls)
    errors = [] if matched else ["build, view, assets, renderer or capture lock differs across clips"]
    if [r["requested"] for r in rows] != list(LOADS):
        errors.append("missing or reordered population levels")
    return {"valid": not errors and all(not r["errors"] for r in rows),
            "errors": errors, "matched_controls": bool(matched),
            "measurement": {"window": [WINDOW.start, WINDOW.stop - 1], "sim_hz": 60,
                            "percentile": "rounded index in sorted samples, zero based",
                            "scope": "synchronized moving clip, before presentation and image readback"},
            "runs": rows}


def markdown(result):
    def show(value):
        return "—" if value is None else str(value)

    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(map(show, row)) + " |")
        lines.append("")

    runs = result["runs"]
    lines = ["# Native resident population", "",
             "Capture checks passed." if result["valid"] else "**Incomplete or mismatched capture.**", ""]
    profiles = [r["controls"]["world"] for r in runs if r.get("controls")]
    if any(p["profile"] != "play look" for p in profiles):
        if any(p["profile"] == "street without props" for p in profiles):
            lines.extend(["**Street without props.** This run omits street furniture, trees, parked cars, "
                          "prop lights, mesh decals, major scenery and water. The full city budget remains unmeasured.", ""])
        elif any(p["profile"] == "street with reduced vegetation" for p in profiles):
            lines.extend(["**Street with reduced vegetation.** This run omits tree impostors, grown and survey "
                          "tree models, ground plants, mesh decals, major scenery and water. The full city budget remains unmeasured.", ""])
        elif any(p["profile"] == "street without mesh decals" for p in profiles):
            lines.extend(["**Street without mesh decals.** This run omits street mesh decals, major scenery "
                          "and water. The full city budget remains unmeasured.", ""])
        elif any(p["profile"] == "street only" for p in profiles):
            lines.extend(["**Street only.** This character test omits major scenery and water. "
                          "The full city budget remains unmeasured.", ""])
        else:
            lines.extend(["**Reduced world.** These measurements apply only to the listed street configuration.", ""])
        for p in profiles[:1] if result["matched_controls"] else profiles:
            lines.append("Omitted features " + " ".join(f"`{s}`" for s in p["omitted"]) + ".")
            options = p["loading"] + [f"{k} {v:g}" for k, v in p["setup"].items()]
            if options:
                lines.append("Launch options " + " ".join(f"`{s}`" for s in options) + ".")
        lines.append("")
    for error in result["errors"]:
        lines.append(f"- {error}")
    for run in runs:
        for error in run["errors"]:
            lines.append(f"- {run['requested']} residents — {error}")
    lines.extend(["", "Moving play-look clips at 1920 × 1080. Frames 16–47 follow warmup. "
                  "A dash means unavailable. Numbers describe synchronized capture work.", ""])
    if result["matched_controls"]:
        controls = runs[0]["controls"]
        adapter = controls["adapter"]
        wardrobe = "attached" if controls["wardrobe_pass_attached"] else "inactive"
        lines.extend([f"{adapter['name']} ({adapter['backend']}) · {controls['agent_pipeline']} agent pipeline · "
                      f"Hero wardrobe pass {wardrobe} · Resident seed {controls['resident_seed']}", ""])
        if controls["portrait_profile"]:
            lines.extend(["Live motion and realism enabled. The play tier selects nearby poses within "
                          "16 m. The portrait setting defaults to two slots, with a play ceiling of 12. "
                          "The other walkers use the crowd animation path.", ""])
    rows = []
    for run in runs:
        metrics = run.get("metrics") or {}
        population = metrics.get("population", {})
        receipt = run.get("receipt") or {}
        counts = receipt.get("identity_counts", {})
        ranges = []
        for key in ("simulated_walkers", "feed_walker_slots", "active_high_detail_poses"):
            stat = population.get(key)
            ranges.append(f"{stat['min']}–{stat['max']}" if stat else None)
        rows.append([run["requested"], metrics.get("frames"), *ranges, receipt.get("active"),
                     receipt.get("camera_submitted_unique_walkers"), counts.get("uploaded_walker_keys"),
                     counts.get("verified_source_heads"), counts.get("fitted_heads"),
                     counts.get("wardrobe_codes"), counts.get("model_and_palette_variants")])
    table(["Target", "Frames", "Simulated", "Feed slots", "Detail poses", "Active", "Camera walkers",
           "Keys", "DNA heads", "Fits", "Dye codes", "Model + palette"], rows)
    lines.extend(["Ranges cover the timed window. Active walkers, identity and camera counts use frame 47. "
                  "Camera walkers are the union of indirect and direct indexed colour submissions before depth testing. "
                  "Dye codes exclude the unmodified source palette.", ""])
    rows = []
    for run in runs:
        depth = (run.get("receipt") or {}).get("opaque_camera_depth") or {}
        rows.append([run["requested"], *(depth.get(k) for k in
                     ("tested", "visible", "ordinary", "hero", "untested", "queries"))])
    table(["Target", "Depth tested", "Opaque visible", "Ordinary", "Hero", "Untested", "Queries"], rows)
    lines.extend(["Frame 47 uses a post-submit replay against the retained camera depth. "
                  "Opaque visible counts unique walker keys passing at least one opaque query. "
                  "Ordinary and hero counts can overlap. Untested submissions and missing measurements "
                  "do not establish occlusion. Opaque hair cards and strand cores are included. "
                  "Translucent surfaces and post effects are excluded. "
                  "Final pixel ownership is unavailable.", "", "## Time in ms", "",
                  "Each cell shows p50 / p95 / maximum using the native rounded index. "
                  "Service includes GPU backpressure. Paced submit intervals use 31 adjacent pairs. "
                  "Feed builds include live pose evaluation. GPU skinning shares render passes. "
                  "CPU and GPU overlap. Frame 47 includes draw counting.", ""])
    rows = []
    for key, label in TIME_LABELS.items():
        cells = []
        for run in runs:
            stat = (run.get("metrics") or {}).get("timing_ms", {}).get(key)
            cells.append(" / ".join(f"{stat[k]:.3f}" for k in ("p50", "p95", "max")) if stat else None)
        rows.append([label, *cells])
    table(["Interval", *map(str, LOADS)], rows)
    lines.extend(["## Frame 47 draw work", ""])
    rows = []
    for run in runs:
        receipt = run.get("receipt") or {}
        indirect = receipt.get("camera_indirect_draws") or {}
        direct = receipt.get("hero_direct_draws") or {}
        rows.append([run["requested"], indirect.get("people_opaque"), indirect.get("people_transparent"),
                     direct.get("forward_indexed"), direct.get("post_indexed"), direct.get("subsurface_mask_indexed"),
                     direct.get("subsurface_resolve"), direct.get("velocity_indexed"),
                     receipt.get("people_color_commands_excluding_strands")])
    table(["Target", "Opaque", "Transparent", "Hero forward", "Hero post", "Mask", "Resolve", "Velocity",
           "Colour without strands"], rows)
    rows = []
    for run in runs:
        receipt = run.get("receipt") or {}
        strands = receipt.get("strand_color_draws") or {}
        rows.append([run["requested"], strands.get("core"), strands.get("fringe"), strands.get("resolved"),
                     receipt.get("people_color_commands")])
    table(["Target", "Strand core", "Strand fringe", "Resolved scalp", "People colour total"], rows)
    lines.extend(["The total adds issued strand draws to the nonempty indexed people commands. "
                  "It excludes shadows, depth-only, mask, resolve and velocity work. "
                  "A command can cover multiple instances. Missing strand counters and the experimental "
                  "stacked scalp path leave the total unavailable.", "",
                  "## Memory in MiB", "", "Before → after each clip. Peak resident memory covers the process lifetime. "
                  "Hero allocations are part of agent allocations.", ""])
    rows = []
    for group, names in MEMORY.items():
        for key in names:
            cells = []
            for run in runs:
                memory = run.get("memory_bytes") or {}
                values = [(memory.get(p) or {}).get(group, {}).get(key) for p in ("before_clip", "after_clip")]
                cells.append(" → ".join(f"{v / 2**20:.1f}" if count(v) else "—" for v in values))
            rows.append([key.replace("_", " "), *cells])
    table(["Allocation", *map(str, LOADS)], rows)
    lines.append("These clips exclude presentation and image readback from timed work. "
                 "They do not establish a visual verdict or an idle-machine frame budget.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="directory with residents-NNN.json sidecars")
    parser.add_argument("--plan", type=Path, help="controlled clip plan to validate and match")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--street-only", action="store_true",
                          help="require every documented street-only omission for a character test")
    profiles.add_argument("--street-no-mesh-decals", action="store_true",
                          help="require the street-only omissions and disabled mesh decal placement")
    profiles.add_argument("--street-memory", choices=STREET_MEMORY,
                          help="require street-only omissions, disabled mesh decals and reduced vegetation "
                               "or no props, with optional muted audio")
    profiles.add_argument("--reduced-world", action="store_true",
                        help="report a separately labeled street run with selected world features disabled")
    parser.add_argument("--require-portrait", action="store_true",
                        help="require the fitted and varied portrait profile with live motion and realism")
    parser.add_argument("--require-depth", action="store_true",
                        help="require frame 47 opaque visibility queries and strand draw counts for each camera")
    args = parser.parse_args()
    if not args.run and not args.plan:
        parser.error("provide a run or a clip plan")
    try:
        plan = validate_plan(read(args.plan)) if args.plan else None
        if not args.run:
            print("Four matched moving clips with independent simulation pools and render caps.")
            return 0
        rows = []
        for load in LOADS:
            try:
                rows.append(report(read(args.run / f"{name(load)}.json"), load, plan,
                                   reduced_world=args.reduced_world, require_portrait=args.require_portrait,
                                   street_only=args.street_only, street_no_mesh_decals=args.street_no_mesh_decals,
                                   require_depth=args.require_depth, street_memory=args.street_memory))
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                rows.append({"requested": load, "errors": [str(exc)]})
        result = compare(rows)
        out = args.run / "population"
        out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
        print(f"{'PASS' if result['valid'] else 'INVALID'} {out}.md and {out}.json")
        return 0 if result["valid"] else 1
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

"""Read the native --editor-check proof directories. Never launch the game."""
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import proof
sys.path.pop(0)

# Each of these edits has its own paired renderer survey in editor_proof.
VIEWS = ("01-play", "04-light", "05-object", "10a-coverage", "11-restored")
SAMPLES = ("visited", "candidates", "decoded", "overflow", "cross_page_selected",
           "cross_page_fallback", "visibility_input", "shading_triangles",
           "hardware_triangles", "tiny_triangles", "tiny_samples", "tiny_visible_samples", "hybrid_passes",
           "cutout_visible_samples", "kit_paint_decodes")
PAINT = ("visible", "compute_reads", "fragment_decodes", "ordinary_decodes")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def numbers(row, keys):
    result = {k: row.get(k) for k in keys}
    for k, n in result.items():
        require(n is None or type(n) is int and n >= 0, f"invalid count {k}")
    return result


def check_log(path, *, editor=True):
    ready = False
    slots = None
    with path.open(errors="replace") as lines:
        for i, line in enumerate(lines, 1):
            # Older producers could write READY and images after a failed
            # Queue::submit. Never trust the final line or the images alone.
            if ((hasattr(proof, "renderer_error") and proof.renderer_error(line))
                    or any(s in line.lower() for s in ("uncaptured error", "gpu: device lost",
                           "wgpu error", "validation error", "renderer failed:", "panicked at",
                           "earth live proof failed:", "[dev:gpu][err]", "shader parsing error"))):
                raise ValueError(f"invalid renderer in {path}:{i}")
            ready |= line.strip() == "Earth live READY"
            match = re.search(r"Nanite camera: (\d+) rigid UV0 cutout slots registered", line)
            if match:
                slots = int(match[1])
    if editor:
        require(ready, f"{path} lacks native play readiness")
    return slots


def paired(path):
    doc = json.loads(path.read_text())
    status, survey = doc["earth_status"], doc["earth_features"]
    # Use the producer's validation for current revision, city and agent
    # state. Establish that both halves of the stored pair still agree.
    for key in ("revision", "presented_revision", "presented_frame", "same_frame"):
        require(status[key] == survey[key], f"different {key} in {path}")
    require(status["same_frame"] is True, f"unpaired frame in {path}")
    proof.paired_reply(dict(status, feature_rendering=survey["rendering"]))
    require(status["rendering"]["nanite_pages"] == survey["rendering"]["nanite_pages"],
            f"Nanite status and survey disagree in {path}")
    return status, survey["rendering"]["activation"]["features"]


def page_reads(reads):
    for flag in ("active", "strip_roots"):
        require(reads.get(flag) is None or type(reads[flag]) is bool, f"invalid {flag}")
    r = numbers(reads, (
        "depth", "peak_depth", "queue_limit", "completed", "uploaded_pages", "upload_limit",
        "peak_uploads_per_update", "misses", "stale", "failures", "degraded_pages", "recovered",
        "directory_bytes", "stored_root_bytes", "stored_page_bytes", "strip_pages", "raw_pages",
        "frame_bytes_read", "verified_bytes"))
    for count, limit in (("peak_depth", "queue_limit"), ("depth", "queue_limit"),
                         ("peak_uploads_per_update", "upload_limit"),
                         ("uploaded_pages", "completed")):
        if r[count] is not None and r[limit] is not None:
            require(r[count] <= r[limit], f"{count} exceeds {limit}")
    return dict(r, active=reads.get("active"), strip_roots=reads.get("strip_roots"))


def static_assembly(sample, reads):
    """Keep the observation's producer identity. Never substitute a newer upload."""
    raw = sample.get("static_assembly")
    if raw is None:
        return None
    supplier = raw["supplier"]
    require(supplier in ("physical_cache", "repacked_cache", "memory", "unavailable"),
            "unknown static page supplier")
    counts = numbers(raw, ("pinned_triangles", "resident_child_triangles",
                           "resident_leaf_detail_triangles", "miss_fallback_triangles",
                           "packed_resident_triangles"))
    require(None not in counts.values(), "incomplete static assembly")
    child = counts["resident_child_triangles"]
    resident = child + counts["resident_leaf_detail_triangles"]
    require(counts["packed_resident_triangles"] <= resident
            and counts["miss_fallback_triangles"] <= child + counts["pinned_triangles"],
            "invalid static assembly subsets")
    before = numbers(raw, ("verified_uploads_before_draw",))["verified_uploads_before_draw"]
    if supplier in ("physical_cache", "repacked_cache"):
        require(reads["active"] is True and before is not None
                and (not resident or before > 0)
                and reads["uploaded_pages"] is not None and before <= reads["uploaded_pages"],
                "static camera pages lack prior verified uploads")
        if reads["directory_bytes"] is not None:
            require((reads["directory_bytes"] > 0) == (supplier == "physical_cache"),
                    "inconsistent static cache supplier")
    else:
        require(before is None and reads["active"] is not True, "unexpected verified upload")
        require(supplier != "unavailable" or resident == 0, "unavailable pages in static camera")
    return dict(counts, supplier=supplier, verified_uploads_before_draw=before,
                resident_triangles=resident)


def skinned_camera(renderer):
    """Agent counts run on their own delayed ring, separate from static visibility."""
    camera = (renderer.get("posed_page_cull") or {}).get("skinned_camera")
    if camera is None:
        return None
    out = numbers(camera, ("frames", "meshes", "leaves"))
    sample = camera.get("sample")
    if sample is None:
        return dict(out, sample=None)
    counts = numbers(sample, ("age", "commands", "instances", "trimmed_commands",
                              "omitted_triangles", "live_source_commands", "live_omitted_triangles",
                              "live_bounds_commands", "live_fallback_commands"))
    for subset, total in (("trimmed_commands", "commands"), ("live_source_commands", "commands"),
                          ("live_omitted_triangles", "omitted_triangles")):
        if counts[subset] is not None and counts[total] is not None:
            require(counts[subset] <= counts[total], f"{subset} exceeds {total}")
    bounds, bypass = counts["live_bounds_commands"], counts["live_fallback_commands"]
    if bounds is not None and bypass is not None:
        require(bounds + bypass == counts["live_source_commands"]
                and (bounds or not counts["live_omitted_triangles"]), "invalid live fallback counts")
    # A valid current palette cannot stand in for an older fallback or lost pose.
    pose = sample.get("palette_at_cull")
    if pose is not None:
        require(type(pose.get("valid")) is bool and counts["age"] and out["frames"]
                and counts["age"] < out["frames"], "invalid delayed pose")
        pose = dict(numbers(pose, ("model", "uploads")), valid=pose["valid"])
        require(None not in pose.values() and (pose["valid"] or not bounds),
                "invalid pose used for live bounds")
        current = camera.get("live_palette")
        if current is not None:
            latest = numbers(current, ("model", "uploads"))
            require(latest["model"] == pose["model"] and latest["uploads"] is not None
                    and latest["uploads"] >= pose["uploads"], "inconsistent palette history")
    return dict(out, sample=dict(counts, palette_at_cull=pose))


def observation(renderer, runtime, revision, frame, reads):
    """A pending exact readback and a previously consumed copy are different samples."""
    f = runtime.get("feedback") or {}
    n = renderer.get("nanite_observation")
    serial = f.get("submitted_serial")
    same = (f.get("submitted_revision") == revision and f.get("submitted_frame") == frame
            and type(serial) is int and serial > 0)
    if n is not None:
        require(same and n["observed_frame"] == frame and n["observed_revision"] == revision
                and n["observed_serial"] == serial and n["consumed_serial"] == f["consumed_serial"]
                and max(n["consumed_serial"], n["retired_through"]) < serial
                and f["submitted_copy_skipped"] is False, "stale pending Nanite copy")
        active = n["source_shading_active"]
        source = "pending"
    elif (same and f.get("state") == "measured" and f.get("source_serial") == serial
          and f.get("consumed_serial") == serial and f.get("age_frames") == 0
          and f.get("source_revision") == revision and f.get("source_frame") == frame):
        n, active, source = runtime, f["source_shading_active"], "consumed"
    else:
        return None
    return camera_counts(n, active, reads, source, serial)


def camera_counts(n, active, reads, source, serial):
    out = numbers(n, SAMPLES)
    require(not out["overflow"], "Nanite traversal overflow")
    if out["tiny_visible_samples"] is not None:
        require(out["hybrid_passes"] and out["tiny_samples"] is not None
                and out["tiny_visible_samples"] <= out["tiny_samples"],
                "tiny winners lack matching hybrid samples")
    paint = n.get("kit_paint_samples")
    if paint is not None:
        paint = numbers(paint, PAINT)
        require(None not in paint.values(), "incomplete paint measurement")
    require(type(active) is bool, "missing shading state")
    require(active or (not any(out[k] for k in SAMPLES[6:]) and paint is None),
            "shading measurements on a bypassed view")
    # Adaptive surfaces use the shared camera index stream even without the
    # material visibility pass. One parent emits one through four faces.
    out.update(numbers(n, ("tessellated_patches", "tessellated_triangles")))
    patches, triangles = out["tessellated_patches"], out["tessellated_triangles"]
    if patches is not None and triangles is not None:
        require(patches <= triangles <= 4 * patches, "invalid adaptive topology")
    return dict(out, source=source, serial=serial, shading=active, paint=paint,
                static_assembly=static_assembly(n, reads))


def view(path, image, enabled):
    status, features = paired(path)
    frame, revision = status["presented_frame"], status["revision"]
    require(image["revision"] == revision and image["frame"] > frame,
            f"image and survey differ in {path}")
    camera = image["camera"]
    for k in ("eye_m", "forward"):
        require(len(camera[k]) == 3 and all(math.isfinite(x) for x in camera[k]), "bad camera")
    require(0 < camera["fov_y_deg"] < 180 and len(image["viewport"]) == 2
            and all(type(v) is int and v > 0 for v in image["viewport"]), "bad view")
    r = status["rendering"]
    pages = r["nanite_pages"] or {}
    survey = features["nanite-pages"]
    require(survey["launch_request"] is enabled, f"wrong nanite-pages request in {path}")
    if pages:
        require(type(pages.get("applied")) is bool and type(pages.get("requested")) is bool,
                f"unknown page activation in {path}")
    if not enabled:
        require(not pages.get("applied") and not pages.get("requested")
                and not survey.get("resolved"), f"disabled pages still active in {path}")
    runtime = pages.get("runtime") or {}
    coverage = pages.get("coverage") or {}
    reads = page_reads(runtime.get("fine_reads") or {})
    graph = runtime.get("graph_partition") or {}
    feedback = runtime.get("feedback") or {}
    previous = coverage.get("frame") or {}
    displacement = pages.get("displacement") or {}
    sample = observation(r, runtime, revision, frame, reads)
    # A real delayed GPU copy can explain a still, but never promote it to
    # the survey's exact observation or use it to fill missing fields.
    delayed = None
    age = numbers(feedback, ("age_frames",))["age_frames"]
    if (age and feedback.get("state") == "measured" and feedback.get("source_serial")
            and feedback["source_serial"] == feedback.get("consumed_serial")
            and type(feedback.get("source_shading_active")) is bool):
        delayed = camera_counts(runtime, feedback["source_shading_active"], reads,
                                "delayed", feedback["source_serial"])
    reasons = [why for why in (survey.get("inactive_reason"), pages.get("fallback"),
               runtime.get("fallback"), reads.get("fallback"), coverage.get("camera_fallback")) if why]
    active = bool(pages.get("applied") is True and pages.get("requested") is True
                  and survey.get("resolved") is True and not coverage.get("parked"))
    return dict(frame=frame, image_frame=image["frame"], revision=revision,
                pages="applied" if active else "fallback" if enabled else "off",
                reasons=reasons, observation=sample, skinned_camera=skinned_camera(r),
                displacement=dict(state=displacement.get("state"), **numbers(displacement, (
                    "diced_assets", "placed", "clustered", "adaptive_charts", "adaptive_patches",
                    "projected_charts", "projected_missing"))),
                lod=pages.get("nanite_lod"), compressed=runtime.get("compressed_clusters"),
                graph=dict(state=graph.get("state"), **numbers(graph, (
                    "roots", "parents", "source_triangles", "root_triangles"))),
                reads=reads, layout_cache_hit=pages.get("layout_cache_hit"),
                banks=numbers(coverage.get("active_banks") or {}, ("kit", "building", "model", "landmark")),
                consumed=dict(state=feedback.get("state"), frame=feedback.get("source_frame"),
                    age_frames=age, delayed=delayed,
                    revision=feedback.get("source_revision"), serial=feedback.get("source_serial"),
                    **numbers(previous, ("visible", "fine", "coarse", "groups_drawn", "groups_refined",
                                         "kit_visible", "kit_triangles", "rejected_count"))))


def run(folder, enabled):
    slots = check_log(folder / "result.log")
    inputs = json.loads((folder / "inputs.json").read_text())
    args = inputs["args"]
    switches = [s for s in args if s in ("--nanite-pages", "--no-nanite-pages")]
    require(inputs.get("editor_check") is True and "--play" in args and switches
            and (switches[-1] == "--nanite-pages") == enabled, f"wrong editor-check inputs in {folder}")
    commits = list(inputs["commits"].values())
    require(len(commits) == 1 and re.fullmatch("[0-9a-f]{40}", commits[0]), "missing proof commit")
    trace = json.loads((folder / "editor.json").read_text())
    rows = {e["image"]: e for e in trace if e.get("image") in VIEWS}
    samples = {}
    for name in VIEWS:
        samples[name] = view(folder / (name + ".renderer.json"), rows[name], enabled)
    frames = [sample["frame"] for sample in samples.values()]
    require(frames == sorted(set(frames)), f"repeated or reordered play views in {folder}")
    poses = [(rows[name]["camera"], rows[name]["viewport"]) for name in VIEWS]
    return dict(directory=str(folder), commit=commits[0], registered_cutout_slots=slots,
                views=samples), poses, args


def compare_walk(on, off, all_casters=None):
    """Pair player input, feet, lens and release on every recorded draw."""
    from earth_perf.light_receipts import clip_frame, clip_plan, clip_sequence, count, flag
    switches = ("posed-page-cull", "nanite-lod", "nanite-city")

    sides = [(on, "enabled", (True, True, True)), (off, "ordinary", (False, False, False))]
    if all_casters is not None:
        if __package__:
            from . import skin_walk
        else:
            import skin_walk
        sides.append((all_casters, "all_casters", (False, True, True)))

    def plan(folder, expected):
        check_log(folder / "result.log", editor=False)
        specs, vsm, (sha, args, settings) = clip_plan(folder)
        require(vsm and tuple(flag(args, key) for key in switches) == expected,
                "need explicit camera and shadow switches")
        excluded = {"--" + prefix + key for prefix in ("", "no-") for key in switches}
        return specs, sha, [a for a in args if a not in excluded], settings

    inputs = plan(on, sides[0][2])
    for folder, _, expected in sides[1:]:
        require(plan(folder, expected) == inputs, "unmatched walk inputs")
    specs, sha, _, _ = inputs
    gaps, walks = set(), {}
    for spec in specs:
        name = spec["name"]
        route = []
        clocks = []
        counts = dict(live_bounds=0, live_fallback=0, shadow_kept=0, shadow_culled=0,
                      body_frames=0, velocity_available=0, palette_uploads=0)
        audit = skin_walk.Walk(sha) if all_casters is not None else None
        for folder, side, expected in sides:
            enabled = expected[0]
            clip = json.loads((folder / (name + ".json")).read_bytes())
            require(tuple(flag(clip["command_line"], k) for k in switches) == expected,
                    "wrong walk switches")
            step = clip_sequence(spec, clip, sha, True, walking=True)
            if audit:
                audit.begin(side, folder, clip)
            for n, row in enumerate(clip["frames"]):
                view = clip_frame(folder, spec, clip, row, n, n * step, walking=True)
                image = view.pop("sha256")
                view.update(feet=row["player"]["feet"], step=row["player"]["step"],
                            day=clip["day_of_year"], time=clip["world_time_s"],
                            size=[clip["width"], clip["height"]])
                status = row["posed_page_cull"]
                camera = skinned_camera(row)
                pages = status["people_pages"] or []
                require(status["asked"] is enabled and status["active"] is enabled,
                        "missing requested shadow path")
                if audit:
                    audit.frame(n, row, camera)
                if not enabled:
                    require(route[n]["view"] == view, f"unmatched walk at {view['file']}")
                    require(not pages and (expected[1] or camera is None), "ordinary walk still uses posed lists")
                    route[n][side + "_sha256"] = image
                    continue
                counts["body_frames"] += 1
                counts["velocity_available"] += int(row["agent_velocity_available"] is True)
                for p in pages:
                    require(count(p["kept"]) and count(p["left_out"]), "invalid shadow count")
                    counts["shadow_kept"] += p["kept"]
                    counts["shadow_culled"] += p["left_out"]
                route.append(dict(view=view, enabled_sha256=image, camera=camera, shadows=pages))
                sample = camera and camera["sample"]
                pose = sample and sample["palette_at_cull"]
                if not pose:
                    gaps.add(name + " missing pose")
                    continue
                require(count(sample["live_bounds_commands"]) and count(sample["live_fallback_commands"]),
                        "missing live pose counts")
                serial = camera["frames"] - sample["age"]
                require(not clocks or (serial > clocks[-1][0] and pose["uploads"] >= clocks[-1][1]),
                        "stale walk cull")
                clocks.append((serial, pose["uploads"]))
                counts["live_bounds"] += sample["live_bounds_commands"]
                counts["live_fallback"] += sample["live_fallback_commands"]
        if clocks:
            counts["palette_uploads"] = clocks[-1][1] - clocks[0][1]
        distance = max(math.dist(r["view"]["feet"], route[0]["view"]["feet"]) for r in route)
        if distance <= 0.28:
            gaps.add(name + " no movement beyond arrival radius")
        for key in ("live_bounds", "shadow_kept", "velocity_available", "palette_uploads"):
            if not counts[key]:
                gaps.add(name + " no " + key)
        if counts["live_fallback"]:
            gaps.add(name + " used a fallback pose")
        walks[name] = dict(frames=route, counts=counts, displacement_m=distance)
        if audit:
            result = audit.finish()
            walks[name]["skeletal"] = result
            gaps.update(name + " " + reason for reason in result["gaps"])
    return dict(commit=sha, clips=walks, gaps=sorted(gaps),
                scope="Same foot and camera transforms. Camera counts use the reported older palette. "
                      "Shadow counts cover all people. Velocity availability does not establish "
                      "motion vector accuracy, ray agreement or final pixel parity.")


def compare(on, off):
    left, poses, args = run(on, True)
    right, reference, controls = run(off, False)
    require(poses == reference, "different editor cameras or viewport")
    gaps = []
    if left["commit"] != right["commit"]:
        gaps.append("different revisions")

    def others(flags):
        return [s for s in flags if not s.startswith(("--nanite-", "--no-nanite-"))]

    if others(args) != others(controls):
        gaps.append("other launch arguments differ")
    if any((x["observation"] or {}).get("shading_triangles") for x in right["views"].values()):
        gaps.append("control still has camera material winners")
    views = list(left["views"].values())
    current = [x for x in views if x["pages"] == "applied" and x["observation"]]
    samples = [x["observation"] for x in current]
    # Cold roots can decode before any disk upload. A hot cache can retain
    # verified pages outside the camera. Only credit the exact emitted cut.
    streamed = [x for x in current if (cut := x["observation"]["static_assembly"])
                and cut["verified_uploads_before_draw"] and cut["resident_triangles"]
                and x["reads"]["verified_bytes"] and x["reads"]["completed"]]
    live = [s for x in views if x["pages"] == "applied"
            and (s := (x["skinned_camera"] or {}).get("sample"))
            and s["commands"] and s["live_bounds_commands"] and s["live_fallback_commands"] is not None
            and (pose := s["palette_at_cull"]) and pose["valid"] and pose["uploads"]]
    # A valid frame can have no eligible geometry. Count positive observations
    # per view, never sum the same surface or a cumulative counter over edits.
    seen = {
        "P-N01 decoded": [x for x in samples if x["decoded"]],
        "P-N01 physical cache consumption": [x for x in streamed
                                             if x["observation"]["static_assembly"]["supplier"] == "physical_cache"
                                             and x["reads"]["directory_bytes"] and x["reads"]["frame_bytes_read"]],
        "P-N02 cross-page selected": [x for x in samples if x["cross_page_selected"]],
        "P-N03 fine uploads": [x for x in current if x["reads"]["active"] and x["reads"]["uploaded_pages"]],
        "P-N03 bounded verified page consumption": [x for x in streamed
            if all(x["reads"][k] for k in ("queue_limit", "peak_depth", "upload_limit", "peak_uploads_per_update"))],
        "P-N04 LOD traversal": [x for x in current if x["lod"] and x["observation"]["visited"]
                                 and x["observation"]["candidates"]],
        "P-N05 graph parents registered": [x for x in current if x["graph"]["state"] == "active"
                                            and x["graph"]["parents"]],
        "P-N06 active banks": [x for x in current if any(x["banks"].values())],
        "P-N07 hybrid samples": [x for x in samples if x["shading"] and x["tiny_samples"]
                                   and x["tiny_triangles"] and x["hardware_triangles"]],
        "P-N07 hybrid winners": [x for x in samples if x["shading"] and x["tiny_visible_samples"]
                                   and x["tiny_triangles"] and x["hardware_triangles"]],
        "P-N08 UV0 mask winners": [x for x in samples if x["shading"] and x["cutout_visible_samples"]],
        "P-N09 paint consumers": [x for x in samples if x["shading"] and x["kit_paint_decodes"]
                                   and x["paint"] and x["paint"]["visible"] and x["paint"]["compute_reads"]],
        "P-N10 adaptive camera indices": [x for x in current
            if x["displacement"]["state"] == "adaptive_patches" and x["displacement"]["clustered"]
            and x["displacement"]["adaptive_charts"] and x["displacement"]["adaptive_patches"]
            and x["observation"]["tessellated_patches"] and x["observation"]["tessellated_triangles"]],
        "P-N15 delayed live bounds": live,
        "P-N15 delayed live omissions": [s for s in live if s["live_omitted_triangles"]],
    }
    gaps.extend(k for k, v in seen.items() if not v)
    if any(x["static_assembly"] is None for x in samples):
        gaps.append("static camera page consumption unmeasured")
    if len(current) != len(views):
        gaps.append("missing exact-frame readback or page fallback")
    if any(x["reasons"] or x["reads"]["degraded_pages"] for x in views):
        gaps.append("reported fallback")
    if any(x["paint"] and x["paint"]["compute_reads"] + x["paint"]["fragment_decodes"]
           != x["paint"]["visible"] for x in samples):
        gaps.append("paint consumers differ from pre-depth coverage")
    visible = any(x["shading"] and x["visibility_input"] and x["shading_triangles"] for x in samples)
    if not visible:
        gaps.append("no winning camera triangles")
    return dict(status="PARTIAL" if gaps else "ACTIVITY_ONLY", gaps=gaps,
                views_with_activity={k: len(v) for k, v in seen.items()},
                scope=("Activation only. Static assembly identifies emitted indices before visibility. "
                       "Disk codec counts describe the full cache. Upload counts are cumulative. "
                       "Consumed counts may predate a survey. Tiny samples precede arbitration. "
                       "Tiny winners and mask coverage are before ordinary "
                       "city depth. Paint counts exclude textures and lighting. Adaptive counts are camera "
                       "indices before shading. Live bounds and omissions describe earlier agent culls. "
                       "No inference about pose matching, parity, "
                       "single evaluation, travel, cracks, material identity, motion or task acceptance."),
                enabled=left, disabled=right)

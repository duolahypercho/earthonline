# SPDX-License-Identifier: Apache-2.0
"""Replay the studio's one-second flat walk. GPU use is opt-in and serialized."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import struct
import subprocess

import studio
import studio_weight
from studio_contacts import measure


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def recipe():
    actor = next(p for p in studio.PEOPLE if p["name"] == "actor-1")
    shots = [dict(name=f"tick-{t:03}", tick=t, full=True, hour=12.5, speed=1.30,
                  side_deg=30, distance_m=6, fov_deg=22, game_camera=True, take={})
             for t in range(61)]
    shots.append(dict(shots[30], name="repeat"))
    return dict(studio=True, studio_poses_only=True, width=512, height=512, subjects=[actor],
                live_motion=True, people_motions=True, screen_lighting=True, shots=shots)


def export(spec, binary):
    key = "walk-" + secrets.token_hex(6)
    studio.prepare_outputs()
    card = studio.PRIVATE / "cards" / (key + ".json")
    out = studio.PRIVATE / "renders" / key
    with card.open("x") as f:
        json.dump(spec, f, indent=2)
    print(out, flush=True)
    with out.with_suffix(".log").open("x") as log:
        subprocess.run([binary, card, out], cwd=studio.NATIVE, env=studio.ENV,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (out / "binary.sha256").write_text(digest(binary))
    return out


def check_pose(frame, tick, actor, cast_hash, fit_hash, source):
    motion = frame["motion"]
    perf = actor["performance"]
    expected = motion["performance"]
    require(frame["tick"] == tick and frame["speed_m_s"] == 1.3 and frame["heading_deg"] == 0
            and frame["subject"] == actor["name"] and frame["live_motion"]
            and frame["manifest"] == cast_hash and frame["fit"] == fit_hash
            and motion["controller"] == "player_body_loco" and motion["walk_weight"] >= .9999
            and motion["second"]["slot"] == 0 and motion["second"]["loop"] == "Neutral"
            and expected["citizen_key"] == str(perf["citizen_key"])
            and expected["initial_stride_phase"] == perf["stride_phase"]
            and expected["start_tick"] == perf["start_tick"]
            and expected["sample_tick"] == tick + 60 + perf["start_tick"]
            and all(motion["second"][k] == v for k, v in source.items()),
            f"Input identity or motion mismatch at {tick}")
    rows = frame["skin_rows"]
    require(len(rows) == frame["pose_rows"] and len(rows) >= 165 and
            all(math.isfinite(x) for r in rows for x in r), "Bad skin palette")
    packed = b"".join(struct.pack("<4f", *r) for r in rows)
    require(hashlib.sha256(packed).hexdigest() == motion["pose_rows_sha256"],
            f"Pose rows do not match the native SHA-256 at {tick}")
    joints = frame["joints"]
    require(len(joints) == len({j["name"] for j in joints}) == 55, "Missing joints")
    for i, joint in enumerate(joints):
        require(all(math.isfinite(x) for x in joint["xyz"]) and len(joint["xyz"]) == 3
                and all(0 < x < 1 for x in joint["uv"]) and len(joint["uv"]) == 2
                and ((i == 0 and joint["parent"] is None)
                     or (0 <= joint["parent"] < i and math.isfinite(joint["stretch"]))),
                f"Invalid joint {i} at {tick}")


def tread(frames):
    # Same-vertex contact, separate from bind-relative ankle and toe metrics.
    # Restore path travel so a stationary foot has zero horizontal velocity.
    feet = {}
    for side, name in enumerate(("left", "right")):
        starts, previous = {}, {}
        lows, adjacent, stance, contact, intervals = [], [], [], [], []
        for frame in frames:
            tick = frame["tick"]
            shoe = frame["tread"]
            low = shoe["low_m"][side]
            current = {}
            lows.append(low)
            for index, (x, y, z) in shoe["touching"][side]:
                p = (x, y, z + frame["speed_m_s"] * tick / 60)
                require(y <= 1e-5 and index not in current, "Bad tread sample")
                current[index] = p
                if index in previous:
                    a = previous[index]
                    adjacent.append(math.hypot(p[0]-a[0], p[2]-a[2]))
                    stance.append(math.dist(p, starts[index]))
            require(bool(current) == (low <= 1e-5), "Inconsistent minimum tread height")
            if current:
                contact.append(tick)
            if current.keys() & previous.keys():
                intervals.append(tick)
            starts = {k: starts.get(k, v) for k, v in current.items()}
            previous = current
        feet[name] = dict(contact_ticks=contact, vertex_pairs=len(adjacent),
                          continuing_intervals=len(intervals),
                          max_penetration_mm=1000 * max(0, -min(lows)),
                          max_lift_mm=1000 * max(lows),
                          max_adjacent_horizontal_mm=1000 * max(adjacent) if adjacent else None,
                          max_plant_3d_mm=1000 * max(stance) if stance else None)
    error = max(abs(min(f["tread"]["low_m"])) for f in frames)
    passed = error < 1e-4 and all(
        foot["vertex_pairs"] > 15 and foot["max_plant_3d_mm"] < 1 and foot["max_lift_mm"] > 10
        for foot in feet.values())
    return dict(passed=passed, max_support_error_mm=1000 * error, feet=feet,
                no_contact_ticks=[f["tick"] for f in frames if not any(f["tread"]["touching"])],
                vertices=frames[0]["tread"]["vertices_checked"])


def support_transfer(frames):
    """Report true tread samples and sensitivity bands separately from the pass criteria."""
    def footprint(frame, side):
        leg = ("Left", "Right")[side]
        joints = {j["name"]: j["xyz"] for j in frame["joints"]}
        index, p = min(frame["tread"]["touching"][side], key=lambda entry: entry[1][1])
        return dict(side=leg, tick=frame["tick"], vertex=index,
                    z_from_ankle_mm=1000 * (p[2] - joints[leg + "Foot"][2]),
                    z_from_toe_base_mm=1000 * (p[2] - joints[leg + "ToeBase"][2]))

    changes, overlaps, interrupted = [], [], []
    for i in range(1, len(frames) - 1):
        before, now, after = frames[i-1:i+2]
        for side, name in enumerate(("left", "right")):
            if now["tread"]["touching"][side]:
                continue
            first = dict(before["tread"]["touching"][side])
            last = dict(after["tread"]["touching"][side])
            if first and last:
                interrupted.append(dict(side=name, tick=now["tick"],
                                        gap_mm=1000 * now["tread"]["low_m"][side],
                                        same_vertices=sorted(first.keys() & last.keys())))
    # Describe the first heel and last toe of each complete two-shoe
    # transfer without prescribing how many samples either should occupy.
    begin = None
    for i, frame in enumerate(frames):
        touching = list(map(bool, frame["tread"]["touching"]))
        if all(touching):
            if begin is None:
                begin = i
            continue
        if begin and any(touching):
            prior = list(map(bool, frames[begin - 1]["tread"]["touching"]))
            if sum(prior) == 1 and touching != prior:
                overlaps.append(dict(first_contact=footprint(frames[begin], touching.index(True)),
                                     last_contact=footprint(frames[i-1], prior.index(True)),
                                     samples=i-begin))
        begin = None
    for a, b in zip(frames, frames[1:]):
        first = list(map(bool, a["tread"]["touching"]))
        second = list(map(bool, b["tread"]["touching"]))
        if sum(first) == sum(second) == 1 and first != second:
            outgoing, incoming = first.index(True), second.index(True)
            changes.append(dict(
                last_contact=footprint(a, outgoing), first_contact=footprint(b, incoming),
                incoming_gap_before_mm=1000 * a["tread"]["low_m"][incoming],
                outgoing_gap_after_mm=1000 * b["tread"]["low_m"][outgoing]))
    return dict(hz=60, direct_swaps=changes, rolling_transfers=overlaps,
                interrupted_contacts=interrupted,
                both_touching_ticks=[f["tick"] for f in frames if all(f["tread"]["touching"])],
                near_both_ticks_by_mm={str(mm): [f["tick"] for f in frames
                                                if max(f["tread"]["low_m"]) <= mm / 1000]
                                       for mm in (1, 2, 5)},
                method="0.01 mm indexed contact. Wider bands are sensitivity checks only. "
                       "Between-tick timing and foot forces are unknown.")


def measured_lods(frames):
    samples = [f["tread_lods"] for f in frames]
    result = dict(identical_vertex_set=all(t["identical_vertex_set"] for t in samples),
                  identical_positions=all(t["identical_positions"] for t in samples))
    for level in ("lod0", "lod1"):
        meshes = [t[level] for t in samples]
        # The material point set is fixed. Clearance, patch size and pose
        # depend on the sample, even when both draws use identical shoes.
        varying = ("low_m", "touching", "posed_sha256", "heel_low_m", "forefoot_low_m",
                   "heel_points", "forefoot_points")
        info = {k: v for k, v in meshes[0].items() if k not in varying}
        require(all(all(m[k] == v for k, v in info.items()) for m in meshes),
                f"{level} shoe geometry changed during replay")
        posed = [dict(f, tread=m) for f, m in zip(frames, meshes)]
        result[level] = dict(mesh=info, tread=tread(posed), transfer=support_transfer(posed))
    result["passed"] = all(result[level]["tread"]["passed"] for level in ("lod0", "lod1"))
    return result


def verify(out, spec, index=0):
    require(json.loads((out/"session.json").read_bytes()) == spec, "Card changed")
    actor = spec["subjects"][index]
    folder = out / actor["name"]
    frames = [json.loads((folder / (s["name"] + ".json")).read_bytes()) for s in spec["shots"]]
    again = frames.pop()
    require(dict(again, name=frames[30]["name"]) == frames[30], "Tick 30 replay differs")
    cast = digest(Path(actor["actor"])/"cast.json")
    fit = digest(Path(actor["fit"])/"fit.json")
    manifest = json.loads((studio.NATIVE/"assets/100style-manifest.json").read_bytes())
    entry = next(f for f in manifest["files"] if f["path"] == "skeleton/Neutral_FW/Neutral_FW_skeleton.glb")
    source = {k: entry[k] for k in ("path", "revision", "sha256")}
    require(source["sha256"] == digest(studio.ROOT/"external/people-styles"/source["path"]),
            "Source clip does not match the manifest")
    for t, frame in enumerate(frames):
        check_pose(frame, t, actor, cast, fit, source)
    hashes = [f["motion"]["pose_rows_sha256"] for f in frames]
    require(len(set(hashes)) == len(hashes) and len({f["model"] for f in frames}) == 1,
            "Frozen pose or changing model")
    max_stretch = max(abs(j["stretch"]) for f in frames for j in f["joints"][1:]) * 1000
    audit = frames[-1]["motion"]["pre_edit_audit"]
    require(audit["frame_count"] == 61, "Missing continuous live telemetry")
    velocities = [f["motion"]["pre_edit_telemetry"]["max_joint_vel_deg_s"] for f in frames]
    return dict(lods=measured_lods(frames) if frames[0].get("tread_lods") else None,
                ticks=len(frames), repeat_tick=30, repeat_sha256=hashes[30],
                source=source, fit=fit, manifest=cast, max_joint_stretch_mm=max_stretch,
                peak_velocity_tick=velocities.index(max(velocities)), weight=studio_weight.measure(frames),
                native_audit=audit, tread=tread(frames), transfer=support_transfer(frames),
                joint_estimates=measure(frames[::3])), frames


def render_card(spec, baseline=None, live=0, candidate=None, side=False):
    shots = []
    for shot in spec["shots"][:-1:3]:
        if baseline is None:
            shots.append(shot)
            continue
        for i in (0, 1):
            source = candidate if i == live else baseline
            path = Path(spec["subjects"][0]["name"]) / (shot["name"] + ".json")
            take = dict(reference_pose=str(source / path)) if source else {}
            shots.append(dict(shot, name=f"track{i}-" + shot["name"], take=take))
    if side:
        require(candidate and baseline, "Side comparison needs two saved palettes")
        shots += [dict(s, side_deg=-90, name="side-" + s["name"]) for s in shots]
    return dict(spec, studio_poses_only=False, shots=shots)


def movie_from_pngs(movie, paths, paired=False, floor=None):
    # Review copy only. Feed the native PNGs in tick order, alternating
    # reference then current for each two-column frame.
    if movie.exists():
        return
    import imageio_ffmpeg
    vf = ["tile=2x1:nb_frames=2:padding=0:margin=0"] if paired else []
    if floor is not None:
        vf.append(f"drawbox=x=0:y={round(floor)}:w=iw:h=2:color=0x143246@0.72:t=fill")
    layout = ["-vf", ",".join(vf)] if vf else []
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-threads", "1",
                    "-filter_threads", "1", "-f", "image2pipe", "-framerate", "40" if paired else "20",
                    "-vcodec", "png", "-i", "pipe:0", *layout, "-an", "-c:v", "libx264", "-threads", "1",
                    "-pix_fmt", "yuv420p", "-crf", "12", "-movflags", "+faststart", "-n", movie],
                   input=b"".join(p.read_bytes() for p in paths), check=True)


def projection(camera):
    # Native camera's unrolled, square, unjittered view. The actor stays
    # centred. Adding odometer travel here would move the ground markers.
    yaw, pitch = camera["yaw"], camera["pitch"]
    sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
    focal = .5 / math.tan(math.radians(camera["fov_y_deg"]) * .5)

    def uv(point):
        x, y, z = (a - b for a, b in zip(point, camera["camera"]))
        d = x*sy - z*cy
        depth = d*cp + y*sp
        require(depth > 0, "Point behind camera")
        return [.5 + focal*(x*cy + z*sy)/depth, .5 - focal*(y*cp - d*sp)/depth]
    return uv


def profile_frames(out, frames, track):
    # Only projection changes with the side camera. Keep the original
    # identity, source, skin and world-space joint checks in check_visual.
    result = frames.copy()
    first = None
    for i in range(0, 61, 3):
        ref = frames[i]
        path = out / ref["subject"] / f"side-track{track}-tick-{i:03}.json"
        frame = json.loads(path.read_bytes())
        camera = {k: frame[k] for k in ("camera", "yaw", "pitch", "fov_y_deg")}
        first = first or camera
        require(first == camera and abs(camera["yaw"] - math.pi/2) < 1e-5
                and abs(camera["camera"][0] + 6) < 1e-5 and camera["fov_y_deg"] == 22,
                f"Wrong profile camera at {path}")
        project = projection(camera)
        joints = frame["joints"]
        for j, rendered in zip(ref["joints"], joints, strict=True):
            require(dict(j, uv=rendered["uv"]) == rendered
                    and math.dist(rendered["uv"], project(j["xyz"])) < 1e-6,
                    f"Profile joint or projection mismatch at {path}")
        lod = "lod" + str(frame["draws"][0]["lod"])
        mesh = ref["tread_lods"][lod]
        # Project each planted vertex on the actual ground at its own depth.
        # The centreline is a perspective reference, not the test for slip.
        markers = [[project([x, 0, z]) for _, (x, _, z) in side] for side in mesh["touching"]]
        result[i] = dict(ref, joints=joints, floor=dict(y=512*project([0, 0, 0])[1], markers=markers))
    return result


def check_visual(out, frames, prefix="", control=False, reference=None, baseline_track=False):
    from studio_pixels import inspect_frame
    paths, samples, review = [], [], []
    for ref in frames[::3]:
        path = out / ref["subject"] / (prefix + ref["name"])
        frame = json.loads(path.with_suffix(".json").read_bytes())
        draw = frame["draws"][0]
        bones = b"".join(struct.pack("<4f", *row) for row in ref["skin_rows"][:55 * 3])
        require(frame.get("replayed_palette", False) == control
                and all(frame[k] == ref[k] for k in ("model", "fit", "manifest", "joints", "tick"))
                and draw["pose_upload"]["bone_sha256"] == hashlib.sha256(bones).hexdigest()
                and frame["motion"]["pose_rows_sha256"] == ref["motion"]["pose_rows_sha256"]
                and (control or frame["motion"] == ref["motion"]), f"GPU receipt differs at {path}")
        mesh = ref["tread"]
        if ref.get("tread_lods"):
            mesh = ref["tread_lods"]["lod" + str(draw["lod"])]
            require(draw["reduced_live_mesh"] == mesh["reduced_live_mesh"] and
                    draw["mesh_slice"][:2] == [mesh["base_vertex"], mesh["vertex_count"]],
                    f"Measured shoe and rendered mesh differ at {path}")
        png = path.with_suffix(".png")
        paths.append(png)
        samples.append(dict(tick=ref["tick"], sha256=digest(png), pixels=inspect_frame(png),
                            exposure=frame["exposure"], lod=draw["lod"]))
        sides = [s for s, points in zip(("Left", "Right"), mesh["touching"]) if points]
        review.append(dict(src=png.relative_to(out).as_posix(), tick=ref["tick"],
                           joints=ref["joints"], floor=ref.get("floor"), contact=" + ".join(sides) or "None",
                           speed=ref["motion"]["pre_edit_telemetry"]["max_joint_vel_deg_s"]))
    # H.264 is a review copy. Only the original PNGs have an exact chroma key.
    movie = out / (prefix + "walk.mp4")
    movie_from_pngs(movie, paths)
    template = (studio.HERE / "studio_review.html").read_text(encoding="utf-8")
    velocities = [f["motion"]["pre_edit_telemetry"]["max_joint_vel_deg_s"] for f in frames]
    require(len({s["lod"] for s in samples}) == 1, "LOD changed during the take")
    level = "lod" + str(samples[0]["lod"])
    contact = [f["tread_lods"][level] if f.get("tread_lods") else f["tread"] for f in frames]
    stretch = [1000 * max(abs(j["stretch"]) for j in f["joints"][1:]) for f in frames]
    details = dict(peak=dict(tick=velocities.index(max(velocities)), speed=max(velocities)),
                   both=sum(all(t["touching"]) for t in contact),
                   contact=[list(map(bool, t["touching"])) for t in contact],
                   stretch_mm=stretch, lod=level.upper() if frames[0].get("tread_lods") else "Source",
                   track="Reference" if control else "Current")
    if reference:
        details["other"] = [dict(joints=f["joints"]) for f in reference[::3]]
        details["track"] = "Reference" if baseline_track else "Current"
    template = template.replace("/*__DETAILS__*/null", json.dumps(details, allow_nan=False))
    if frames[0].get("floor"):
        template = template.replace('href="comparison.mp4"', 'href="side-comparison.mp4"')
    page = out / (prefix + "review-" + secrets.token_hex(4) + ".html")
    with page.open("x", encoding="utf-8") as f:
        f.write(template.replace("walk.mp4", movie.name).replace("__FRAMES__", json.dumps(review, allow_nan=False)))
    return dict(file=str(movie), page=str(page), sha256=digest(movie), samples=samples, fps=20,
                lighting=frame["lighting"], backend=frame["backend"],
                ok=all(s["pixels"]["ok"] for s in samples))


def view_run(args, spec, frames, binary, report):
    baseline = None
    if args.baseline:
        require(re.fullmatch("walk-[0-9a-f]{12}", args.baseline), "Invalid baseline ID")
        baseline = studio.PRIVATE / "renders" / args.baseline
        old_report, old_frames = verify(baseline, spec)
        for a, b in zip(old_frames, frames):
            for key in ("model", "manifest", "fit", "tick", "speed_m_s", "heading_deg",
                        "pos_scale", "rot_xyzw", "live_motion"):
                require(a[key] == b[key], f"Actor input changed at {a['tick']} for {key}")
            for key in ("controller", "performance", "walk_weight", "first", "second"):
                require(a["motion"].get(key) == b["motion"].get(key),
                        f"Animation input changed at {a['tick']} for {key}")
        old_report["binary_sha256"] = (baseline / "binary.sha256").read_text()
        report["baseline"] = old_report
    candidate = None
    if args.paired_poses:
        require(baseline and args.resume and args.resume != args.baseline,
                "Two different saved walks are required to replay both poses")
        candidate = studio.PRIVATE / "renders" / args.resume
        require(report["native_audit"]["passed"] and report["lods"] and report["lods"]["passed"]
                and report["tread"]["passed"] and report["max_joint_stretch_mm"] <= 1,
                "Verify the candidate CPU replay before a paired capture")
    if args.visual:
        require(candidate or digest(binary) == report["binary_sha256"], "Binary changed since pose export")
        card = render_card(spec, baseline, secrets.randbelow(2), candidate, args.side)
        renderer = digest(binary)
        out = studio.capture(card, "walk-view-" + secrets.token_hex(6), binary)
        require(renderer == digest(binary), "Renderer changed during capture")
        with (out / "renderer.sha256").open("x") as f:
            f.write(renderer)
    else:
        require(re.fullmatch("walk-view-[0-9a-f]{12}", args.existing_view), "Invalid view ID")
        out = studio.PRIVATE / "renders" / args.existing_view
    print(out, flush=True)
    card = json.loads((out / "session.json").read_bytes())
    live = int(card["shots"][0]["take"].get("reference_pose", "") == str(
        baseline / spec["subjects"][0]["name"] / "tick-000.json")) if baseline else 0
    require(card == render_card(spec, baseline, live, candidate, args.side), "Unexpected render card")
    report["paired_poses"] = bool(candidate)
    if (out / "renderer.sha256").exists():
        report["renderer_sha256"] = (out / "renderer.sha256").read_text()
    review_pair(out, frames, old_frames if baseline else None, report, live, bool(candidate), "")
    if args.side:
        report["side"] = {"baseline": {}}
        review_pair(out, profile_frames(out, frames, live), profile_frames(out, old_frames, 1-live),
                    report["side"], live, True, "side-")


def review_pair(out, frames, old_frames, report, live, candidate, prefix):
    baseline = old_frames is not None
    old_report = report.get("baseline")
    report["visual"] = check_visual(out, frames, f"{prefix}track{live}-" if baseline else "",
                                    control=bool(candidate), reference=old_frames if baseline else None)
    if baseline:
        old_report["visual"] = check_visual(out, old_frames, f"{prefix}track{1-live}-", True, frames, baseline_track=True)
        require(old_report["visual"]["ok"], "Reference framing failed")
        comparison = []
        for i in range(0, 61, 3):
            pair = [json.loads((out / frames[i]["subject"] / f"{prefix}track{k}-tick-{i:03}.json").read_bytes())
                    for k in (0, 1)]
            for field in ("camera", "yaw", "pitch", "fov_y_deg", "time_of_day", "lighting",
                          "exposure", "manifest", "fit", "mesh", "hair", "backend", "facial_controls"):
                require(pair[0][field] == pair[1][field], f"Comparison mismatch at {i} for {field}")
            require(pair[0]["draws"][0]["lod"] == pair[1]["draws"][0]["lod"], "LOD mismatch")
            comparison.extend(out / frames[i]["subject"] / f"{prefix}track{k}-tick-{i:03}.png"
                              for k in (1-live, live))
        movie = out / (prefix + "comparison.mp4")
        floor = frames[0].get("floor", {}).get("y")
        movie_from_pngs(movie, comparison, paired=True, floor=floor)
        report["comparison"] = dict(left="baseline", right="current", file=str(movie),
                                    sha256=digest(movie), fps=20, floor_center_px=floor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=studio.BINARY)
    parser.add_argument("--resume", help="Private walk directory name")
    parser.add_argument("--baseline", help="Saved walk ID to render alongside the current walk")
    parser.add_argument("--paired-poses", action="store_true",
                        help="Render two verified CPU exports through the same native renderer")
    parser.add_argument("--side", action="store_true", help="Include a fixed profile comparison and floor reference")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--visual", action="store_true", help="Render the walk under one GPU lock")
    modes.add_argument("--existing-view", help="Review previously rendered walk directory without GPU")
    args = parser.parse_args()
    require(not args.side or (args.paired_poses and (args.visual or args.existing_view)),
            "Use --side with --paired-poses and a visual run")
    spec = recipe()
    binary = args.binary.resolve()
    if args.resume:
        require(re.fullmatch("walk-[0-9a-f]{12}", args.resume), "Invalid walk ID")
        out = studio.PRIVATE / "renders" / args.resume
    else:
        out = export(spec, binary)
    report, frames = verify(out, spec)
    report["binary_sha256"] = (out / "binary.sha256").read_text()
    if args.visual or args.existing_view:
        view_run(args, spec, frames, binary, report)
    file = out / ("audit-" + secrets.token_hex(4) + ".json")
    file.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(file, flush=True)
    require(report["native_audit"]["passed"] and report["tread"]["passed"]
            and (not report["lods"] or report["lods"]["passed"])
            and report["max_joint_stretch_mm"] <= 1 and report.get("visual",{}).get("ok",True)
            and report.get("side", {}).get("visual", {}).get("ok", True),
            "Review failed measurements in the audit")


if __name__ == "__main__":
    main()

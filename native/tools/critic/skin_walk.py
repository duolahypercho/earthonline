"""Check current skeletal submissions in a native walk triplet, without rendering."""
from collections import Counter
import json
from pathlib import Path

from earth_perf.light_receipts import count, finite, flag, require, xyz


def positive(n):
    return count(n) and n > 0


def same(a, b, keys):
    return all(a[k] == b[k] for k in keys.split())


def materials(actor):
    """Only classified, weighted, indexed faces establish a material category."""
    source = actor.get("materials")
    if source is None:
        return False, False
    skin = cloth = tagged = total = 0
    seen = set()
    for s in source["sections"]:
        key = s["material"], s["role"], s["weighted"]
        n = s["triangles"]
        require(count(key[0]) and count(key[1]) and type(key[2]) is bool and positive(n)
                and key not in seen, "invalid submitted material")
        seen.add(key)
        total += n
        if key[1]:
            tagged += n
        if key[2]:
            # eo-agents material roles: face/body skin, cloth.
            skin += n if key[1] in (1, 2) else 0
            cloth += n if key[1] == 9 else 0
    unknown = source["unclassified_triangles"]
    require(count(unknown) and (tagged + unknown) * 3 == actor["indices"]
            and total * 3 <= actor["indices"], "material count outside the submitted span")
    for key, value in (("weighted_skin_triangles", skin), ("weighted_cloth_triangles", cloth)):
        n = source.get(key)
        require((not tagged and n is None) or (tagged and count(n) and n == value),
                "inconsistent weighted material category")
    return skin > 0, cloth > 0


def check_pose(pose):
    require(xyz(pose["position"]) and len(pose["rotation"]) == 4 and all(map(finite, pose["rotation"]))
            and count(pose["clip"]) and all(finite(pose[k]) for k in
                ("walk_phase", "clip_phase", "scale", "steer", "speed"))
            and pose["scale"] > 0, "invalid submitted pose")


def motion(actor):
    velocity = actor.get("velocity")
    if velocity is None:
        return False, None
    require(velocity["shared_camera_command"] is True and type(velocity["history_bound"]) is bool,
            "velocity did not use the camera command")
    previous = velocity["previous_pose"]
    if previous is None:
        require(velocity["mode"] == "no_valid_history", "claimed motion without history")
        return False, None
    check_pose(previous)
    require(velocity["history_bound"], "motion without bound history")
    if velocity["mode"] == "live_palette":
        rows = velocity["previous_live_palette_rows"]
        delta = velocity["changed_live_palette_rows"]
        require(actor["rig"][2] == 1 and positive(rows) and rows == 3 * actor["rig"][1]
                and count(delta) and delta <= rows, "invalid palette motion")
        return True, delta
    if velocity["mode"] == "baked_animation":
        require(actor["rig"][2] == 0, "live rig used baked history")
        return True, None
    return False, None


def rays(admission):
    picks, slots = {}, set()
    for p in admission["picks"]:
        i, slot = p["agent_index"], p["slot"]
        require(count(i) and i not in picks and count(slot) and slot < 32 and slot not in slots
                and positive(p["indices"]) and p["indices"] % 3 == 0 and count(p["first_index"])
                and xyz(p["position"]), "invalid or duplicate actor or ray slot")
        slots.add(slot)
        picks[i] = p
    return picks


def ray_matches(actor, pick):
    ray = actor.get("ray")
    if ray is None:
        require(pick is None, "missing actor for a published ray pick")
        return False
    require(pick and pick["position"] == actor["pose"]["position"] and pick["model"] == actor["model"]
            and same(ray, pick, "slot lod first_index indices"), "ray pick does not match submission")
    require(type(ray["same_pose_input"]) is bool
            and ray["same_pose_input"] is ray["same_source_includes_camera_span"], "ambiguous ray ownership")
    if not ray["same_pose_input"]:
        return False
    start = actor["source_first_index"]
    require(actor["lod"] == pick["lod"] and pick["live_hero_vertices"] == 0
            and pick["first_index"] <= start
            and start + actor["indices"] <= pick["first_index"] + pick["indices"],
            "camera span not in traced source")
    return True


def joined_actors(skin, picks, subject):
    """Only return actor records backed by distinct in-bounds opaque instances."""
    actors, groups, instances = {}, {}, set()
    require(len(skin["actors"]) <= 12 and count(skin["matched_instances"])
            and skin["matched_instances"] >= len(skin["actors"]) and count(skin["shared_mesh_commands"]),
            "invalid actor sample size")
    for a in skin["actors"]:
        i, instance = a["agent_index"], a["instance"]
        require(count(i) and count(instance) and i not in actors and instance not in instances
                and a["player"] is (i == subject) and positive(a["command_instances"])
                and count(a["model"]) and count(a["mesh"]) and count(a["lod"]) and a["lod"] <= 1
                and len(a["rig"]) == 3 and all(map(count, a["rig"])) and a["rig"][1] > 0
                and positive(a["indices"]) and a["indices"] % 3 == 0 and type(a["base_vertex"]) is int
                and count(a["source_first_index"]) and count(a["first_index"])
                and a["streamed"] is (a["first_index"] != a["source_first_index"]),
                "inconsistent or duplicate camera actor")
        check_pose(a["pose"])
        instances.add(instance)
        group = groups.setdefault(a["mesh"], [])
        if group:
            require(same(a, group[0], "command_instances first_index source_first_index indices base_vertex rig materials"),
                    "instanced draws disagree on source")
        group.append(a)
        skin_seen, cloth = materials(a)
        previous, delta = motion(a)
        matched = ray_matches(a, picks.get(i))
        actors[i] = dict(row=a, skin=skin_seen, cloth=cloth, history=previous, changed_rows=delta, ray=matched)
    shared = animated = 0
    for group in groups.values():
        ids = [a["instance"] for a in group]
        require(max(ids)-min(ids) < group[0]["command_instances"], "instance outside shared command")
        if len(ids) > 1:
            shared += 1
            # Every instance on one live palette reads the same joints. For
            # baked clips require two independent poses, histories and ray picks.
            phases = {tuple(a["pose"][k] for k in ("clip", "clip_phase", "walk_phase"))
                      for a in group if a["rig"][2] == 0 and actors[a["agent_index"]]["history"]
                      and actors[a["agent_index"]]["ray"]}
            animated += int(len(phases) > 1)
    require(shared <= skin["shared_mesh_commands"], "unreported shared draw")
    return actors, shared, animated


def page_counts(row, camera, per_page):
    """The ring is delayed. Its mesh witness is not the current actor or pixel."""
    raw = (row["posed_page_cull"]["skinned_camera"] or {})
    sample = camera and camera["sample"]
    pose = sample and sample["palette_at_cull"]
    pages = (raw.get("sample") or {}).get("index_pages")
    if not pages or not pose:
        return None
    pool = raw["index_pages"]
    serial = camera["frames"] - sample["age"]
    require(count(pages["generation"]) and count(pool["generation"])
            and pages["generation"] <= pool["generation"], "invalid skin page generation")
    out = dict(source_frame=serial, palette=pose, generation=pages["generation"])
    for key in ("camera", "sun"):
        channel = pages[key]
        for kind in ("resident_commands", "missing_commands"):
            total, live = channel[kind], channel["live_" + kind]
            require(count(total) and count(live) and live <= total, "invalid skin page counts")
        hits, misses = channel["live_resident_commands"], channel["live_missing_commands"]
        if key == "sun" and not per_page:
            require(not (channel["resident_commands"] or channel["missing_commands"]),
                    "all-casters control still used sun pages")
        witness = channel["witness"]
        if hits:
            require(pages["generation"] > 0 and pose["valid"] and witness and witness["rig"][2] == 1
                    and count(witness["mesh"]) and positive(witness["index_count"]),
                    "missing live page witness")
        out[key] = dict(live_resident=hits, live_missing=misses, witness=witness)
    return out


class Walk:
    """One same-commit route, in enabled, ordinary, all-casters order."""

    def __init__(self, revision):
        self.revision = revision
        self.errors = set()
        self.runs = {}
        self.reference = {}
        self.binary = None

    def gap(self, reason):
        self.errors.add(self.side + ": " + reason)

    def begin(self, side, folder, clip):
        self.side = side
        self.counts = Counter()
        self.frames = []
        self.runs[side] = dict(frames=self.frames, counts=self.counts)
        self.previous = self.page_clock = None
        meta = json.loads((folder / "inputs.json").read_bytes())
        if meta.get("skin_clip_evidence") is not True:
            self.gap("missing diagnostic skin capture gate")
        else:
            build = clip["build"]
            executable = build.get("exe_sha256")
            require(build.get("commit") == self.revision and isinstance(executable, str) and len(executable) == 64
                    and all(c in "0123456789abcdef" for c in executable)
                    and self.binary in (None, executable), "unmatched compiled walk release")
            self.binary = executable
            args = meta["args"]
            recorded = clip["command_line"]
            if recorded and not recorded[0].startswith("--"):
                recorded = recorded[1:]
            if recorded[-2:-1] == ["--out"]:
                recorded = recorded[:-2]
            require(args.count("--clip") == recorded.count("--clip") == 1, "unmatched recorded walk command")
            i = args.index("--clip") + 1
            require(recorded[:i] == args[:i] and recorded[i+1:] == args[i+1:]
                    and Path(recorded[i]).parts[-2:] == ("capture", "clip.json"),
                    "unmatched recorded walk command")
            for key in ("hero-locomotion", "rt-scene-match", "rt-player-lod", "taa-polish", "cluster-view",
                        "devlogs", "scene-light-capture", "nanite-pages"):
                if flag(args, key) is not True:
                    self.gap("missing --" + key)
            for key in ("nanite-city", "nanite-lod", "posed-page-cull"):
                require(args.count("--" + key) + args.count("--no-" + key) == 1,
                        "ambiguous walk control")

    def frame(self, n, row, camera):
        frame = dict(sim_frame=row["sim_frame"], state="missing")
        self.frames.append(frame)
        if self.side != "ordinary":
            pages = page_counts(row, camera, self.side == "enabled")
            frame["delayed_pages"] = pages
            if pages is None:
                self.gap("missing delayed index page sample")
            else:
                clock = pages["source_frame"], pages["palette"]["uploads"]
                require(not self.page_clock or clock[0] > self.page_clock[0] and clock[1] >= self.page_clock[1],
                        "stale walk page sample")
                self.page_clock = clock
                for key in ("camera", "sun"):
                    for part in ("live_resident", "live_missing"):
                        self.counts[key + "_" + part] += pages[key][part]
        sample = row.get("player_trace_sample") or {}
        frame["state"] = sample.get("state", "missing")
        if frame["state"] != "current":
            self.gap("player trace " + str(frame["state"]))
            return
        skin = sample.get("skeletal")
        if skin is None or "invalid_ray_picks" not in skin:
            self.gap("legacy receipt lacks the full actor ownership checks")
            return
        stamp, admission = sample["current"], sample["skin_admission"]
        require(all(count(stamp[k]) for k in ("epoch", "frame", "upload", "palette_upload"))
                and stamp == sample["source"] == skin["source"] == admission["stamp"]
                and count(sample["source_age_frames"]) and not sample["source_age_frames"],
                "stale skeletal source")
        rt = sample["rt_scene_frame"]
        require(count(rt) and rt == admission["rt_scene_frame"] == admission["last_tlas_frame"],
                "stale trace scene")
        if self.previous:
            old, tick, previous_rt = self.previous
            require(stamp["epoch"] == old["epoch"] and rt > previous_rt
                    and stamp["frame"] - old["frame"] == row["sim_frame"] - tick
                    and stamp["upload"] >= old["upload"] and stamp["palette_upload"] >= old["palette_upload"],
                    "stale or skipped actor frame")
            self.counts["palette_uploads"] += stamp["palette_upload"] - old["palette_upload"]
        self.previous = stamp, row["sim_frame"], rt
        require(all(count(skin[k]) and not skin[k] for k in ("invalid_commands", "invalid_ray_picks")),
                "ambiguous skeletal camera or ray ownership")
        subject = sample["agent_index"]
        flagged = sample["flagged_upload"]
        require(count(subject) and flagged["people"] == 1 and flagged["unknown"] == 0
                and flagged["person_index"] == subject
                and sample["current_player"] == admission["player"]
                and same(sample, admission["player"], "agent_index model position"),
                "wrong flagged player")
        picks = rays(admission)
        require(admission.get("trace") == picks.get(subject), "published player pick mismatch")
        actors, shared, animated = joined_actors(skin, picks, subject)
        self.counts["shared_draws"] += shared
        self.counts["instanced_poses"] += animated
        for a in actors.values():
            for role in ("skin", "cloth"):
                if a[role] and a["ray"] and a["history"]:
                    self.counts[role + "_joined"] += 1
        frame.update(stamp=stamp, rt_frame=rt, actors=len(actors), shared_draws=shared,
                     instanced_poses=animated, matched_instances=skin["matched_instances"],
                     unverified_instances=skin["unverified_instances"])
        frame["submissions"] = [dict(agent_index=i, model=v["row"]["model"], mesh=v["row"]["mesh"],
                                     history=v["history"], ray_matches=v["ray"],
                                     weighted_skin=v["skin"], weighted_cloth=v["cloth"])
                                for i, v in actors.items()]
        player = actors.get(subject)
        if not player or sample.get("camera") is None:
            self.gap("no joined player camera command")
            return
        a, cmd = player["row"], sample["camera"]
        require(same(a, cmd, "mesh lod instance indices first_index source_first_index base_vertex")
                and cmd["scatter_entry"] == subject | (a["lod"] << 28)
                and a["model"] == sample["model"] and a["pose"]["position"] == sample["position"],
                "camera command does not identify the player")
        require(sample["requested"] is admission["requested"], "ray control differs from the admission")
        if sample["requested"] is not True:
            self.gap("player ray LOD was not requested")
        require(a["rig"] == [sample["palette"], sample["joints"], 1]
                and sample["subject_origin"] == admission["subject_origin"] == "live_palette",
                "camera did not use the claimed live palette")
        if camera and frame["delayed_pages"]:
            raw = row["posed_page_cull"]["skinned_camera"]
            require(raw["live_palette"]["uploads"] == stamp["palette_upload"]
                    and raw["live_palette"]["model"] == a["model"]
                    and raw["index_pages"]["generation"] == skin["generation"],
                    "current camera palette or page generation does not match the actor")
            for kind in ("camera", "sun"):
                delayed = frame["delayed_pages"][kind]
                if delayed["live_resident"]:
                    witness = delayed["witness"]
                    require(witness["rig"] == a["rig"], "resident page belongs to another live rig")
                    if witness["mesh"] == a["mesh"]:
                        first = a["source_first_index"]
                        require(witness["base_vertex"] == a["base_vertex"] and witness["first_index"] <= first
                                and first + a["indices"] <= witness["first_index"] + witness["index_count"],
                                "resident page belongs to another actor span")
                        self.counts[kind + "_player_mesh"] += 1
        if self.side == "ordinary":
            require(not a["streamed"] and skin["generation"] is None, "ordinary camera used skin pages")
        elif a["streamed"]:
            require(positive(skin["generation"]), "missing streamed generation")
            self.counts["streamed_player"] += 1
        if player["history"]:
            require(row["agent_velocity_available"] is True, "velocity pass reported without a pipeline")
            self.counts["changed_pose_frames"] += int(bool(player["changed_rows"]))
        elif n:
            self.gap("missing live player velocity history")
        if not player["ray"]:
            self.gap("missing matching player ray submission")
        else:
            require(same(sample["trace"], picks[subject], "slot lod first_index indices vertices"),
                    "player ray command mismatch")
            exact = same(a["ray"], cmd, "indices") and cmd["source_first_index"] == a["ray"]["first_index"]
            require(sample["same_indexed_mesh"] is exact, "wrong full-mesh ray comparison")
            self.counts["ray_matches"] += 1
        frame.update(mesh=a["mesh"], model=a["model"], streamed=a["streamed"], rig=a["rig"],
                     source_first_index=a["source_first_index"], indices=a["indices"],
                     changed_palette_rows=player["changed_rows"], matching_ray=player["ray"],
                     player_skin=player["skin"], player_cloth=player["cloth"])
        identity = {k:a[k] for k in ("model", "mesh", "lod", "base_vertex", "rig", "pose")}
        if self.side == "enabled":
            self.reference[n] = (identity, a["source_first_index"], a["indices"], a["materials"])
        elif n in self.reference:
            original, first, count_, categories = self.reference[n]
            require(original == identity, "unmatched player mesh or pose")
            if self.side == "ordinary":
                require(a["source_first_index"] <= first and first + count_ <= a["source_first_index"] + a["indices"],
                        "clustered camera span outside the ordinary source")
            if first == a["source_first_index"] and count_ == a["indices"]:
                require(a["materials"] == categories, "unmatched player materials")
            elif self.side == "all_casters":
                self.gap("camera span changed with the sun-caster switch")

    def finish(self):
        for self.side, run in self.runs.items():
            needs = ["skin_joined", "cloth_joined", "instanced_poses", "changed_pose_frames",
                     "palette_uploads", "ray_matches"]
            if self.side != "ordinary":
                needs.extend(["streamed_player", "camera_live_resident", "camera_player_mesh"])
            if self.side == "enabled":
                needs.extend(["sun_live_resident", "sun_player_mesh"])
            for key in needs:
                if not run["counts"][key]:
                    self.gap("no " + key)
        missing = ["velocity pixels unmeasured", "ray intersections unmeasured",
                   "per-actor shadow pixels unmeasured", "final image parity unverified"]
        return dict(runs=self.runs, exe_sha256=self.binary, submission_gaps=sorted(self.errors),
                    velocity_pixels=None, ray_intersections=None, shadow_pixels=None,
                    gaps=sorted(self.errors) + missing,
                    scope="Current opaque command inputs and delayed page activity. The page witness identifies "
                          "a mesh on the older palette. Pixel vectors, shadow coverage and ray hits require separate evidence.")

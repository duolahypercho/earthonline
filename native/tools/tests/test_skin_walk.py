"""Three-way skin receipts. Reuse the same camera, PNG and clock fixture as clip verification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_light_receipts import clip_fixture, replace, save
from critic import nanite_play


def frame_sample(tick, streamed, per_page):
    stamp = dict(epoch=1, frame=tick+12, upload=tick+4, palette_upload=tick+1)
    player = dict(agent_index=5, model=8, position=[tick/6, 0, 0])
    rig = [72, 4, 1]
    source = dict(mesh=8, lod=0, indices=6, first_index=888 if streamed else 12,
                  source_first_index=12, base_vertex=-1, instance=5)
    pose = dict(position=player["position"], rotation=[0, 0, 0, 1], scale=1, walk_phase=tick/20,
                clip=0, clip_phase=0, speed=1, steer=0)
    velocity = dict(shared_camera_command=True, history_bound=True, previous_pose=pose,
                    previous_live_palette_rows=12, changed_live_palette_rows=4, mode="live_palette",
                    pixel_vectors=None)
    materials = dict(sections=[dict(material=role, role=role, weighted=True, triangles=1)
                               for role in (1, 9)],
                     weighted_skin_triangles=1, weighted_cloth_triangles=1, unclassified_triangles=0)
    ray = dict(slot=0, lod=0, first_index=12, indices=6)
    trace = dict(ray, vertices=4)
    entry = dict(trace, **player, live_hero_vertices=0)
    lead = dict(source, player=True, model=8, agent_index=5, rig=rig, pose=pose, streamed=streamed,
                command_instances=1, materials=materials, velocity=velocity,
                ray=dict(ray, same_source_includes_camera_span=True, same_pose_input=True, intersection_pixels=None))
    peers = [dict(lead, agent_index=i, player=False, instance=i, pose=dict(pose, walk_phase=i/10),
                  model=4, mesh=4, command_instances=2, rig=[9,4,0], ray=None, velocity=None)
             for i in (1, 2)]
    picks = [entry]
    for peer in peers:
        i = peer["agent_index"]
        peer["velocity"] = dict(velocity, mode="baked_animation", previous_live_palette_rows=None,
                                changed_live_palette_rows=None)
        peer["ray"] = dict(lead["ray"], slot=i)
        picks.append(dict(entry, agent_index=i, slot=i, model=4))
    joined = dict(invalid_commands=0, invalid_ray_picks=0, matched_instances=3, shared_mesh_commands=1,
                  unverified_instances=0, generation=2 if streamed else None, actors=[lead, *peers], source=stamp)
    admission = dict(rt_scene_frame=tick+1, last_tlas_frame=tick+1, stamp=stamp,
                     player=player, subject_origin="live_palette", trace=entry, picks=picks, requested=True)
    sample = dict(player, state="current", source_age_frames=0, source=stamp, current=stamp,
                  requested=True, joints=4, palette=72, same_indexed_mesh=True, subject_origin="live_palette",
                  camera=dict(source, scatter_entry=5), trace=trace, current_player=player, rt_scene_frame=tick+1,
                  flagged_upload=dict(records=1, people=1, unknown=0, person_index=5),
                  skin_admission=admission, skeletal=joined)
    cull = dict(active=per_page, asked=per_page, people_pages=None, skinned_camera=None)
    if streamed:
        witness = dict(mesh=8, rig=rig, first_index=12, index_count=6, base_vertex=-1)
        pages = dict(resident_commands=1, missing_commands=0, live_resident_commands=1,
                     live_missing_commands=0, witness=witness)
        sun = pages if per_page else dict(pages, resident_commands=0, live_resident_commands=0, witness=None)
        live = dict(model=8, valid=True, uploads=tick+1)
        delayed = dict(age=1, palette_at_cull=dict(live, uploads=tick), live_source_commands=1,
                       live_bounds_commands=1, live_fallback_commands=0, commands=2, instances=3,
                       index_pages=dict(generation=2, camera=pages, sun=sun))
        cull["skinned_camera"] = dict(frames=tick+10, sample=delayed, live_palette=live,
                                      index_pages=dict(generation=2))
        if per_page:
            cull["people_pages"] = [dict(kept=1, left_out=0)]
    return sample, cull


def fixture(folder, camera, sun):
    clip_fixture(folder)
    (folder / "result.log").write_text("clip complete")
    path = folder / "capture/clip.json"
    replace(path, lambda clips: clips[0].update(player=dict(steps=[dict(do="walk")])))
    flags = ["--clip", "route", "--play-look", "--virtual-shadow-maps", "--hero-locomotion", "--rt-scene-match",
             "--rt-player-lod", "--taa-polish", "--cluster-view", "--devlogs", "--scene-light-capture",
             "--nanite-pages", "--nanite-lod" if camera else "--no-nanite-lod",
             "--nanite-city" if camera else "--no-nanite-city", "--posed-page-cull" if sun else "--no-posed-page-cull"]
    replace(folder / "inputs.json", lambda d: d.update(args=flags, skin_clip_evidence=True,
            camera=dict(path="capture/clip.json", sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    doc = json.loads((folder / "road.json").read_bytes())
    doc.update(command_line=["eo-app", "--hex-weight-skip", "--sealed-rooms", "--measured-defaults",
                             "--clip", str(path), *flags[2:], "--out", str(folder)],
               settle_at_start=dict(settled=True))
    doc["build"].update(commit="a"*40, exe_sha256="f"*64)
    for n, row in enumerate(doc["frames"]):
        sample, cull = frame_sample(row["sim_frame"], camera, sun)
        row.update(eye=[n, 1, 2], player=dict(mode="foot", body=True, feet=[n, 0, 0], step=0),
                   posed_page_cull=cull, player_trace_sample=sample, agent_velocity_available=True)
    save(folder / "road.json", doc)


class SkeletalWalk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off, self.all = self.folders = [Path(tmp.name) / k for k in ("on","off","all")]
        for folder in self.folders:
            fixture(folder, folder != self.off, folder == self.on)

    def compare(self):
        return nanite_play.compare_walk(*self.folders)["clips"]["road"]["skeletal"]

    def test_triplet_is_input_evidence_only(self):
        result = self.compare()
        self.assertEqual(result["submission_gaps"], [])
        self.assertEqual(result["exe_sha256"], "f"*64)
        self.assertIsNone(result["velocity_pixels"])
        self.assertIsNone(result["ray_intersections"])
        self.assertIn("velocity pixels unmeasured", result["gaps"])
        self.assertIn("ray intersections unmeasured", result["gaps"])
        self.assertEqual(result["runs"]["enabled"]["counts"]["sun_live_resident"], 3)
        self.assertEqual(result["runs"]["all_casters"]["counts"]["sun_live_resident"], 0)
        command = [sys.executable, "-B", HERE.parent / "critic/cluster_feedback.py", "--walk-check", *self.folders]
        out = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertEqual(json.loads(out.stdout)["clips"]["road"]["skeletal"], result)
        self.assertNotIn("skeletal", nanite_play.compare_walk(self.on, self.off)["clips"]["road"])

    def test_defaults_must_be_explicitly_disabled_to_omit_the_prefix(self):
        for folder in self.folders:
            path = folder / "road.json"
            doc = json.loads(path.read_bytes())
            args = doc["command_line"]
            del args[1:args.index("--clip")]
            save(path, doc)
        with self.assertRaisesRegex(ValueError, "invalid measured defaults"):
            self.compare()
        for folder in self.folders:
            replace(folder / "inputs.json", lambda meta: meta["args"].append("--no-measured-defaults"))
            replace(folder / "road.json", lambda d: d["command_line"].insert(-2, "--no-measured-defaults"))
        self.assertEqual(self.compare()["submission_gaps"], [])

    def test_default_prefix_must_match_and_cannot_supply_explicit_controls(self):
        originals = {folder / "road.json": (folder / "road.json").read_bytes() for folder in self.folders}
        for mode in ("changed", "override", "duplicate_marker", "negative", "missing_suffix"):
            for path, initial in originals.items():
                doc = json.loads(initial)
                args = doc["command_line"]
                if mode == "changed" and path.parent == self.all:
                    args[1] = "--glass-by-material"
                elif mode == "override":
                    args[1] = "--rt-scene-match"
                elif mode == "duplicate_marker":
                    args[1] = "--measured-defaults"
                elif mode == "negative":
                    args[1] = "--no-hex-weight-skip"
                elif mode == "missing_suffix":
                    args.remove("--rt-player-lod")
                save(path, doc)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.compare()

    def test_contradictory_owners_stale_clocks_and_wrong_control_are_rejected(self):
        path = self.all / "road.json"
        initial = path.read_bytes()
        for mode in ("stamp", "ray", "source", "command", "duplicate", "instance", "role", "pose", "page",
                     "sun", "slot", "shader", "binary", "switch", "sim", "motion", "route", "palette"):
            doc = json.loads(initial)
            row = doc["frames"][1]
            sample = row["player_trace_sample"]
            actor, _, peer = sample["skeletal"]["actors"]
            delayed = row["posed_page_cull"]["skinned_camera"]["sample"]
            if mode == "stamp":
                sample["source"]["palette_upload"] -= 1
            elif mode == "ray":
                sample["skin_admission"]["last_tlas_frame"] -= 1
            elif mode == "source":
                sample["skeletal"]["source"]["upload"] += 1
            elif mode == "command":
                sample["camera"]["scatter_entry"] += 1
            elif mode == "duplicate":
                peer["agent_index"] = 1
            elif mode == "instance":
                peer["instance"] = 10
            elif mode == "role":
                actor["materials"]["weighted_cloth_triangles"] = 2
            elif mode == "pose":
                actor["pose"]["walk_phase"] = 0.95
            elif mode == "page":
                delayed["age"] += 6
            elif mode == "sun":
                delayed["index_pages"]["sun"] = delayed["index_pages"]["camera"]
            elif mode == "slot":
                sample["skin_admission"]["picks"].append(sample["skin_admission"]["trace"])
            elif mode == "shader":
                sample["skeletal"]["invalid_ray_picks"] = 1
            elif mode == "binary":
                doc["build"]["exe_sha256"] = "e"*64
            elif mode == "switch":
                doc["command_line"].append("--posed-page-cull")
            elif mode == "sim":
                row["sim_frame"] += 1
            elif mode == "route":
                args = doc["command_line"]
                args[args.index("--clip")+1] = str(self.off / "capture/clip.json")
            elif mode == "palette":
                row["posed_page_cull"]["skinned_camera"]["live_palette"]["uploads"] += 1
            elif mode == "motion":
                actor["velocity"]["changed_live_palette_rows"] = 15
            save(path, doc)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.compare()

    def test_old_and_incomplete_inputs_stay_readable_but_have_gaps(self):
        for mode, reason in (("legacy", "legacy receipt"), ("no_probe", "trace missing"),
                             ("no_motion", "velocity history"), ("no_ray", "ray submission")):
            path = self.on / "road.json"
            initial = path.read_bytes()
            doc = json.loads(initial)
            for row in doc["frames"]:
                sample = row["player_trace_sample"]
                if mode == "legacy":
                    del sample["skeletal"]["invalid_ray_picks"]
                elif mode == "no_probe":
                    del row["player_trace_sample"]
                elif mode == "no_motion":
                    sample["skeletal"]["actors"][0]["velocity"] = None
                else:
                    sample["skin_admission"].update(trace=None, picks=sample["skin_admission"]["picks"][1:])
                    sample["skeletal"]["actors"][0]["ray"] = None
                    sample.update(trace=None, same_indexed_mesh=None)
            save(path, doc)
            with self.subTest(mode=mode):
                self.assertTrue(any(reason in k for k in self.compare()["submission_gaps"]))
            path.write_bytes(initial)

    def test_identical_clip_phases_do_not_earn_animation_instancing(self):
        path = self.off / "road.json"
        doc = json.loads(path.read_bytes())
        for row in doc["frames"]:
            actors = row["player_trace_sample"]["skeletal"]["actors"]
            actors[1]["pose"] = actors[2]["pose"]
        save(path, doc)
        self.assertIn("ordinary: no instanced_poses", self.compare()["submission_gaps"])

    def test_unclassified_materials_do_not_earn_skin_or_cloth_coverage(self):
        for folder in self.folders:
            path = folder / "road.json"
            doc = json.loads(path.read_bytes())
            for row in doc["frames"]:
                for actor in row["player_trace_sample"]["skeletal"]["actors"]:
                    actor["materials"] = dict(sections=[], weighted_skin_triangles=None,
                                              weighted_cloth_triangles=None, unclassified_triangles=2)
            save(path, doc)
        gaps = self.compare()["submission_gaps"]
        self.assertIn("enabled: no skin_joined", gaps)
        self.assertIn("enabled: no cloth_joined", gaps)


if __name__ == "__main__":
    unittest.main()

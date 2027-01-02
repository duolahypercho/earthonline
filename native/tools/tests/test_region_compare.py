"""Build regional v2 command arrays and native flight inputs, without a renderer."""
from copy import deepcopy
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import region_compare as check
if __package__:
    from .test_light_receipts import save, replace
else:
    from test_light_receipts import save, replace


HOME = [-35.2785718, 149.1181677, 806]
EAST = [0, 179.99, 100]
WEST = [0, -179.99, 100]
COMMIT = "a"*40


def commands(on, start=0):
    head = [0]*28
    head[15] = head[18] = head[27] = 2
    leaves = struct.pack("<10I", 3, 1, 0, 0, 0, 3, 1, 3, 0, 0) if on else b""
    runs = struct.pack("<10I", 6, 1, start, 0, 0, 0, 0, 0, 0, 0) if on else b""
    raw = struct.pack("<28I", *head) + leaves + runs if on else bytes(112)
    return dict(header=head if on else [], selected_leaves=2*on, selected_triangles=2*on,
                command_slots=2*on, submitted_draws=int(on), copied=on, buffer_bytes=len(raw),
                command_words_le_hex=leaves.hex(), submitted_words_le_hex=runs.hex(),
                readback_sha256=check.digest(raw))


def receipt(folder, name, eye, on, package, session, i):
    frame, revision = 10*(i+1), f"{session}-{i}"
    kit = package is not None
    plan = dict(encoded=kit, leaves=int(kit), bend_leaves=int(kit)) if on else None
    terrain = dict(stitched_indices=6, indices=6*on, direct_indices=6*(not on), attached=on, active=on,
                   leaves=2*on, submissions=4*on, preview_pieces=0, planned_preview_pieces=0,
                   projected_ways=int(kit), paths=plan)
    cut = dict(active=on, requested=on, attached=on, submissions=4*on, leaves=2*on,
               terrain=terrain, evidence_owner=("kit" if kit else "terrain") if on else None,
               kit=dict(active=on and kit, attached=on and kit), routed_objects=int(on and kit), glass_objects=0)
    planet = dict(cell=check.detail_cell(eye), eye_llh=eye, feet_llh=None, input_active=False, view="flight",
                  package_requested=kit, package_revision=package, kit_groups=int(kit), objects=int(kit))
    if kit:
        planet.update(footway_ids=[42], resident_geometry=[["osm/way", 17, 2]])
    camera = dict(eye_m=[0, eye[2], 0], forward=[0, 0, -1], fov_y_deg=52)
    gpu = dict(commands(on), schema="regional-selector-readback-v2", status="recorded",
               same_encoder=True, submitted=True, copy_attempted=True, presented_frame=frame,
               presented_revision=revision, planet=planet, cell=planet["cell"], package_revision=package,
               package_requested=kit, cluster_status=cut, camera=camera, viewport=[16, 8],
               sampled_camera=dict(jitter=[0, 0], view_proj=[1.]*16))
    if on:
        if kit:
            gpu["terrain_submission"] = commands(True)
        sample = dict(slot=1, first_index=3, index_count=3, width_m=2, segment=0, way=42, bend=True,
                      min=[-1]*3, max=[1]*3, from_xz_m=[0, 0], to_xz_m=[1, 0], next_xz_m=[1, 1])
        gpu["terrain_paths"] = dict(selected_leaves=int(kit), selected_triangles=int(kit),
                                    selected_bend_leaves=int(kit), sample=sample if kit else None)
    card = dict(ready=True, invalidations=0, atlas=i+1, previous_atlas=i or None,
                cut="tangent frame changed" if i else "entered region", fallback=None,
                first_capture=dict(frame=1, reused_pages=0, recaptured_pages=6),
                last_capture=dict(frame=4, reused_pages=6, recaptured_pages=0))
    light = dict(ready=True, attached=True, live=True, card_history=card)
    rendering = dict(planet=dict(clusters=cut, lighting=light), regional_clusters_gpu=gpu)
    save(folder / (name + ".json"), dict(native_frame=True, planet=planet, rendering=rendering,
         camera=camera, viewport=gpu["viewport"], presented_frame=frame,
         presented_revision=revision, revision=revision))
    (folder / (name + ".png")).write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 16, 8))
    return planet


def fixture(root):
    package = root / "sample.region"
    package.write_bytes(b"regional package")
    plan = {}
    for route, eye in zip(check.ROUTES, (HOME, EAST, WEST)):
        crossing = route == "region-fence"
        for on in (True, False):
            key = route if on else route + "-control"
            folder = root / key
            folder.mkdir()
            args = ["--play", "--planet", "--devlogs", "--switch-report", "--play-look", "--no-smooth-time",
                    "--no-metalfx", "--planet-at", ",".join(map(str, eye)), check.SWITCHES[on]]
            prefix = ["tools/one_engine.sh", "bench", "proof", "--report", key]
            info = dict(args=args, commits={str(root.parent): COMMIT}, regional_camera=True, against=None)
            controls = dict(planet=True)
            controls.update({"planet-clusters": on, "planet-at": True})
            if crossing:
                info["region_crossing"] = True
                prefix.append("--region-crossing")
                args.extend(["--planet-package", str(package), "--planet-lumen", "--rt-gi",
                             "--lumen-surface-cache", "--lumen-screen-probes"])
                controls.update({k[2:]: True for k in args[-6:] if k.startswith("--")})
            plan[key] = dict(args=prefix + ["--"] + args, cwd=str(root), commit=COMMIT)
            save(folder / "inputs.json", info)
            session = f"host{len(plan)}"
            rev = session + "-0"
            status = dict(revision=rev, presented_revision=rev, presented_frame=2, same_frame=True)
            features = {k: dict(resolved=v, launch_request=v) for k, v in controls.items()}
            save(folder / "earth_status.json", dict(status, rendering=dict(planet=True)))
            save(folder / "earth_features.json", dict(status, rendering=dict(
                 activation=dict(revision=rev, features=features))))
            digest = check.digest(package.read_bytes()) if crossing else None
            receipt(folder, "region", eye, on, digest, session, 0)
            if crossing:
                x = 149.121 if on else 149.1211
                across = receipt(folder, "region-across", [eye[0], x, eye[2]], on, digest, session, 1)
                back = receipt(folder, "region-return", eye, on, digest, session, 2)
                save(folder / "flight.json", [dict(frame=15, direction="right", planet=across),
                                              dict(frame=25, direction="left", planet=back)])
    return plan


class RegionCompare(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plan = fixture(self.root)
        self.home = self.root / "region-fence"
        self.frame = self.home / "region.json"

    def rejected(self, path, edit, message):
        old = path.read_bytes()
        try:
            replace(path, edit)
            with self.assertRaisesRegex(ValueError, message):
                check.verify(self.plan)
        finally:
            path.write_bytes(old)

    def test_both_terrain_owners_and_two_real_time_stops(self):
        self.assertEqual(check.detail_cell(HOME), "60c8c54c70000000")
        self.assertEqual(check.detail_cell(EAST), "72aaaaa2b0000000")
        result = check.verify(self.plan)
        self.assertTrue(result["complete"])
        pair = result["pairs"]["region-fence"]
        self.assertEqual(len(pair["ordinary"]), 3)
        self.assertEqual(pair["ordinary"][2]["direct_indices"], 6)
        away = pair["clustered"][1]
        self.assertFalse(away["exact_camera"])
        self.assertEqual(away["paths"]["sample"]["slot"], 1)
        self.assertEqual(away["card_history"]["state"], "measured")
        self.assertEqual(result["pairs"]["terrain-west"]["clustered"][0]["owner"], "terrain")

    def test_archived_game_requires_its_own_passed_verdict(self):
        evidence = self.root / "native-evidence"
        for label in self.plan:
            source = self.root / label
            archive = evidence / label
            archive.mkdir(parents=True)
            source.rename(archive / "game")
            save(archive / "verdict.json", dict(name=label, report=str(source), exit_code=0))
        self.assertTrue(check.verify(self.plan, evidence)["complete"])
        path = evidence / "region-fence-control" / "verdict.json"
        replace(path, lambda r: r.update(exit_code=1))
        with self.assertRaisesRegex(ValueError, "failed release"):
            check.verify(self.plan, evidence)
        replace(path, lambda r: r.update(exit_code=0, report=str(self.home)))
        with self.assertRaisesRegex(ValueError, "Wrong archive"):
            check.verify(self.plan, evidence)

    def test_release_and_only_one_changed_switch(self):
        wrong = deepcopy(self.plan)
        wrong["terrain-west-control"]["commit"] = "b"*40
        with self.assertRaisesRegex(ValueError, "different release"):
            check.verify(wrong)
        self.rejected(self.home / "inputs.json", lambda r: r.update(commits={"old": COMMIT}), "Saved release")
        self.rejected(self.home / "earth_features.json", lambda r: r.update(presented_frame=8), "Stale")
        side = "region-fence-control"
        self.plan[side]["args"].append("--no-lumen-surface-cache")
        self.rejected(self.root / side / "inputs.json", lambda r: r["args"].append("--no-lumen-surface-cache"),
                      "differs beyond")
        (self.root / "sample.region").write_bytes(b"another package")
        with self.assertRaisesRegex(ValueError, "stale package"):
            check.verify(self.plan)

    def test_missing_crossing_or_stale_flight(self):
        path = self.home / "flight.json"
        self.rejected(path, lambda r: r.pop(), "flight stop")
        self.rejected(path, lambda r: r[0].update(frame=20), "flight stop")
        self.rejected(path, lambda r: r[0]["planet"].update(cell="0"*16), "wrong cell")
        self.rejected(self.home / "region-return.json",
                      lambda d: d["rendering"]["planet"]["lighting"]["card_history"].update(atlas=1),
                      "Stale or inactive")
        (self.home / "region-across.json").unlink()
        with self.assertRaisesRegex(ValueError, "region-across.json"):
            check.verify(self.plan)

    def test_camera_and_submission_provenance(self):
        def wrong_cell(r):
            gpu = r["rendering"]["regional_clusters_gpu"]
            # All saved identities agree with one another but contradict the actual pose.
            gpu["cell"] = gpu["planet"]["cell"] = r["planet"]["cell"] = check.detail_cell(WEST)

        self.rejected(self.root / "terrain-east" / "region.json", wrong_cell, "wrong cell")
        for edit, why in [
            (lambda g: g.update(presented_frame=9), "different camera"),
            (lambda g: g["camera"].update(fov_y_deg=40), "stale projection"),
            (lambda g: g.update(status="unavailable", reason="map callback"), "map callback"),
            (lambda g: g.pop("terrain_submission"), "terrain draw"),
            (lambda g: g["terrain_submission"].update(readback_sha256="a"*64), "draw data changed"),
            # Recompute a legitimate checksum with the same triangle totals but a wrong leader.
            (lambda g: g.update(terrain_submission=commands(True, 3)), "Submitted ranges"),
            (lambda g: g["terrain_paths"]["sample"].update(slot=0), "does not own"),
            (lambda g: g["terrain_paths"]["sample"].update(way=12), "does not own"),
            (lambda g: g["terrain_paths"]["sample"].update(next_xz_m=[2, 0]), "straight bend"),
        ]:
            with self.subTest(why=why):
                self.rejected(self.frame, lambda r: edit(r["rendering"]["regional_clusters_gpu"]), why)

    def test_indirect_and_direct_cannot_own_the_same_terrain(self):
        path = self.root / "terrain-east-control" / "region.json"
        def duplicate(draw):
            r = draw["rendering"]
            for cut in (r["planet"]["clusters"], r["regional_clusters_gpu"]["cluster_status"]):
                cut["terrain"]["indices"] = 6
        self.rejected(path, duplicate, "terrain-only draw owner")
        self.rejected(path, lambda r: r["rendering"]["regional_clusters_gpu"].update(terrain_paths={}),
                      "retained paths")
        (self.root / "terrain-west" / "region.png").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "frame dimensions"):
            check.verify(self.plan)

    def test_encoded_bends_alone_are_not_selected_evidence(self):
        replace(self.frame, lambda r: r["rendering"]["regional_clusters_gpu"]["terrain_paths"].update(
            selected_leaves=0, selected_triangles=0, selected_bend_leaves=0, sample=None))
        result = check.verify(self.plan)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing"], ["region has no selected bend"])


if __name__ == "__main__":
    unittest.main()

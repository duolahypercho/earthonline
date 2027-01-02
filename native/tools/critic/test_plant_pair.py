"""Native-shaped fixtures for moving pinned leaves and ordinary controls."""
from copy import deepcopy
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.earth_perf.test_sun_reuse import render, save
from tools.critic import plant_pair as check

ASSET = "plant/imported/test/leaves"
NAMES = [ASSET + "/" + struct.pack(">f", x).hex() + "-00000000-bf800000" for x in (0, 1)]
IDENTITY = [[int(i == j) for j in range(4)] for i in range(4)]


def plant(i, n, active):
    lo, hi = [i-1, -1, -2], [i+1, 1, 0]
    admitted = active and i == 0
    leaves = [dict(id=idx, min=lo, max=hi, index_count=6, exact=True) for idx in (2, 3)] if admitted else []
    row = dict(scene_id=15+i, first_index=20+12*i, index_count=12, base_vertex=10*i, material=6,
               alpha_cutoff=.5, material_sha256="a"*64, indices_sha256="b"*64, min=lo, max=hi,
               leaf_count=len(leaves), leaves=leaves, leaf_min=lo if admitted else None,
               leaf_max=hi if admitted else None)
    angle = 0 if i else (n+1)/100
    wind = dict(clock_s=12+n/10, direction=[0, 1], amplitude=.01, speed_norm=.2, weather=True)
    return dict(object=NAMES[i], asset=ASSET, root=[i, 0, -1], rows=[row], startup_exact_cutout_rows=int(admitted),
                first_vertex=10*i, vertex_count=8, rest_sha256="d"*64, enabled=not i, scope="object/"+NAMES[i],
                upload_sha256=("d" if i else str(n))*64, pose_xyzw=[math.sin(angle), 0, 0, math.cos(angle)],
                upload_min=[i-.2, -.1, -1.2], upload_max=[i+.2, .7, -.8], vertex_uploads=0 if i else 6*n+1,
                motion="sheltered" if i else "wind pose uploaded", wind=None if i else wind)


def fixture(root, active):
    render(root, "two_level", ["fixed"])
    clip = root / "capture/clip.json"
    spec, = json.loads(clip.read_bytes())
    spec.update(track_plants=NAMES, world_time_s=0, day_of_year=120)
    save(clip, [spec])
    layer = root / "capture/settings-layer.json"
    save(layer, dict(schema="eo-scoped-settings/1", at={
        "object/" + name: {"plant/placed.moves": i == 0} for i, name in enumerate(NAMES)}))
    args = ["--nanite-city" if active else "--no-nanite-city", "--virtual-geometry", "--shared-geometry",
            "--cluster-view", "--nanite-pages", "--nanite-lod", "--physical-materials", "--uv0-maps",
            "--capture-lock", "--weather-fx", "--bounded-draws", "--no-city-bins", "--no-dynamic-res",
            "--no-indirect-count", "--settings-layer"]
    info = json.loads((root / "inputs.json").read_bytes())
    info["args"].extend(args + ["layer.json"])
    info.update(layer=dict(path="capture/settings-layer.json", sha256=check.sun.clip.digest(layer.read_bytes())))
    info["camera"]["sha256"] = check.sun.clip.digest(clip.read_bytes())
    save(root / "inputs.json", info)
    (root / "result.log").write_text("ready\n")
    doc = json.loads((root / "fixed.json").read_bytes())
    doc["command_line"][-2:-2] = args + [str(layer)]
    doc["agents"] = dict(on=True, ready=True, sync_capture=True, feed_late_steps=0, pose_digest="b"*16)
    doc["settle_at_start"] = dict(settled=True, uploads_pending=0, stale_left=0, kit_packs=[], street_packs=[],
        kit_deferred=0, street_deferred=0, lock=dict(locked=True, flushed=True, stable_rounds=8, rounds=10,
        stable_rounds_needed=8, pack_digest="0123456789abcdef"))
    for n, frame in enumerate(doc["frames"]):
        serial = frame["sim_frame"] + 65
        frame["agent_pose"] = dict(state="submitted", count=1, feed_current=True,
                                   sim_time_s=frame["sun_sim_time_s"], sha256=check.sun.clip.digest(bytes([n])*64))
        plants = [plant(i, n, active) for i in (0, 1)]
        fb = dict(source_shading_active=True, state="measured", consumed_serial=serial,
                  submitted_serial=serial, retired_through=0, source_serial=serial)
        runtime = dict(feedback=fb, overflow=0, raster_path="hardware_only", fallback=None,
                       cutout_visible_samples=11 if active else None,
                       cutout_samples_by_scene_row=[[15, 9], [29, 2]] if active else None)
        origins = dict(serial=serial, source_limit=1000, bank_base=1150, index_capacity=1500, material_delta=200,
                       object_count=100, shading_active=True, material_object_count=100 if active else 10,
                       rows=[dict(scene_id=15, route=3 if active else 0, assembly_first=1000 if active else 0,
                                  material_owner=230 if active else None),
                             dict(scene_id=16, route=0, assembly_first=0, material_owner=0 if active else None)])
        receipt = dict(status="measured", lists=[dict(word=0, count=2, bound=4, copied=4)],
                       commands=[dict(word=0, slot=1, scene_id=15, index_count=6 if active else 12,
                                      first_index=1200 if active else 20, instance_count=1, base_vertex=0)],
                       camera_origins=origins)
        visible = [dict(id=2, object=15, level="pinned", min=[-1,-1,-2], max=[1,1,0])] if active else []
        frame.update(near=.5, camera_projection=dict(near=.5, far=1024, view_projection_columns=IDENTITY),
                     tracked_models=dict(plant_draws=receipt, camera_view_proj=IDENTITY),
                     streaming_settled=True, uploads_pending=0, tracked_plants=plants,
                     cluster_geometry=dict(shared_geometry=True, consumed_serial=serial, submitted_serial=serial,
                         roster=dict(camera=active, static_clusters=10, sample_stride=2,
                                     cluster_capacity=check.models.feedback.MAX_SAMPLES+1),
                         visible_samples=visible, rejected_samples=[],
                         nanite_pages=dict(runtime=runtime, applied=True, requested=True, nanite_lod=True, fallback=None)))
    save(root / "fixed.json", doc)
    return doc


class PlantPair(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folders = [Path(work.name) / label for label in ("on", "off")]
        self.docs = [fixture(root, i == 0) for i, root in enumerate(self.folders)]

    def verify(self):
        return check.verify(*self.folders)

    def reject(self, mutate, arm=0, both=False):
        for side in ((0, 1) if both else (arm,)):
            doc = deepcopy(self.docs[side])
            mutate(doc["frames"][1])
            save(self.folders[side] / "fixed.json", doc)
        try:
            with self.assertRaises(ValueError):
                self.verify()
        finally:
            for root, doc in zip(self.folders, self.docs):
                save(root / "fixed.json", doc)

    def test_scoped_motion_and_hidden_unselected_sibling(self):
        result = self.verify()
        self.assertEqual(result["state"], "observed")
        clip = result["clips"]["fixed"]
        self.assertEqual(clip["masked_samples"], 27)
        self.assertEqual(clip["capture_lock"]["agent_poses"]["matched_draws"], len(clip["frames"]))
        for frame in clip["frames"]:
            self.assertEqual(frame["issued_rows"], [15])
            self.assertEqual((frame["clustered_indices"], frame["ordinary_indices"]), (6, 12))

    def test_locked_plant_pair_requires_the_same_submitted_agent_pose(self):
        self.reject(lambda f: f.pop("agent_pose"))
        self.reject(lambda f: f["agent_pose"].update(feed_current=False), both=True)
        self.reject(lambda f: f["agent_pose"].update(sim_time_s=0), both=True)
        self.reject(lambda f: f["agent_pose"].update(sha256="e"*64), arm=1)

    def test_missing_motion_or_wrong_scoped_identity(self):
        for mutation in (dict(scope="asset/" + ASSET), dict(enabled=False), dict(root=[1, 0, -1]),
                         dict(vertex_uploads=1), dict(upload_sha256="0"*64), dict(wind=None),
                         dict(pose_xyzw=[0, 0, 0, 1]), dict(motion="wind at rest")):
            with self.subTest(change=mutation):
                self.reject(lambda f: f["tracked_plants"][0].update(mutation), both=True)
        self.reject(lambda f: f["tracked_plants"][1].update(vertex_uploads=1), both=True)
        self.reject(lambda f: f["tracked_plants"][0]["wind"].update(clock_s=12), both=True)
        self.reject(lambda f: f["tracked_plants"][0]["wind"].update(amplitude=.5))
        self.reject(lambda f: f["tracked_plants"][0].update(upload_sha256="e"*64))

    def test_sweep_and_real_mask_ownership(self):
        self.reject(lambda f: f["tracked_plants"][0].update(upload_min=[-2, 0, -1]), both=True)
        for changes in (dict(exact=False), dict(id=2), dict(index_count=3), dict(max=[.1, .2, -.9])):
            self.reject(lambda f: f["tracked_plants"][0]["rows"][0]["leaves"][1].update(changes))
        for pairs in ([[15, 0], [29, 11]], [[16, 9], [29, 2]], [[15, 7], [15, 4]], [[15, 8]], None):
            self.reject(lambda f: f["cluster_geometry"]["nanite_pages"]["runtime"].update(
                cutout_samples_by_scene_row=pairs))
        self.reject(lambda f: f["cluster_geometry"]["visible_samples"].clear())
        self.reject(lambda f: f["tracked_plants"][0]["rows"][0].update(material_sha256="c"*64))

    def test_missing_duplicated_or_wrong_draw(self):
        for side in (0, 1):
            self.reject(lambda f: f["tracked_models"]["plant_draws"]["commands"].clear(), side)
            self.reject(lambda f: f["tracked_models"]["plant_draws"]["commands"].append(
                dict(f["tracked_models"]["plant_draws"]["commands"][0], slot=0)), side)
            for changes in (dict(first_index=555), dict(base_vertex=9), dict(index_count=0),
                            dict(index_count=15), dict(slot=2), dict(word=1)):
                self.reject(lambda f: f["tracked_models"]["plant_draws"]["commands"][0].update(changes), side)
        self.reject(lambda f: f["tracked_models"]["plant_draws"]["camera_origins"]["rows"][0].update(route=1), 1)
        self.reject(lambda f: f["tracked_models"]["plant_draws"]["camera_origins"]["rows"][0].update(route=2))
        self.reject(lambda f: f["tracked_models"]["plant_draws"]["camera_origins"]["rows"][0].update(material_owner=0))

    def test_stale_camera_and_clock(self):
        self.reject(lambda f: f["tracked_models"]["plant_draws"]["camera_origins"].update(serial=65))
        self.reject(lambda f: f["cluster_geometry"]["nanite_pages"]["runtime"]["feedback"].update(source_serial=65))
        self.reject(lambda f: f["camera_projection"].update(near=.9))
        self.reject(lambda f: f.update(streaming_settled=False))
        self.reject(lambda f: f.update(sun_sim_time_s=99))
        self.reject(lambda f: f.update(sun_sim_time_s=0), both=True)
        self.reject(lambda f: f["tracked_plants"][0]["wind"].update(clock_s=4), both=True)
        self.reject(lambda f: f.update(sim_frame=0), both=True)

    def test_frozen_layer_and_switches(self):
        layer = self.folders[1] / "capture/settings-layer.json"
        layer.write_text("{}")
        with self.assertRaisesRegex(ValueError, "layer digest"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

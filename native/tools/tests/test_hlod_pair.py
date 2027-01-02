"""Offline paired coarse handoffs using native clip and model bank fixtures."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import hlod_pair as pair

if __package__:
    from .test_light_receipts import clip_fixture, save
    from .test_secondary_pair import model
else:
    from test_light_receipts import clip_fixture, save
    from test_secondary_pair import model


def select(m, bits):
    m.update(hlod_state=bits, near_fade=bool(bits & 4), cell_selected=bool(bits & 1),
             district_selected=bool(bits & 2), share_u8=bits >> 8,
             near_selected=m["ready"] and m["detailed"] or bool(bits & 4),
             footprint_selected=not (m["ready"] and m["detailed"]) and bits == 0)


def capture_parts(row, enabled, serial, offset=0):
    tracked = row["tracked_models"]
    m, = tracked["models"]
    row["near"] = 0.1
    row["camera_projection"] = dict(near=row["near"],
                                    view_projection_columns=deepcopy(tracked["camera_view_proj"]))
    issued = tracked["opaque_draws"] = dict(status="measured", commands=[],
        lists=[dict(word=0, count=int(m["detailed"]), bound=1, copied=1)])
    m["upload"] = None
    if not m["ready"]:
        return
    # The two arms allocate the same placed model independently.
    key = hashlib.sha256(m["record"].encode()).digest()[:8][::-1].hex()
    base = (20 if enabled else 50) + offset
    first = (0 if enabled else 600) + 6 * offset
    u = m["upload"] = dict(object=key, base_object=base, base_index=first, base_vertex=base+44,
        parts=[dict(part=i, scene_id=base+i, group=m["group"], resolved_material=7+i,
                    registered_original_material=i if enabled else None,
                    index_offset=6*i, first_index=first+6*i, index_count=6,
                    upload_sha256=digest*64, exclusion=None) for i, digest in enumerate("abd")])
    if not m["detailed"]:
        return
    part = u["parts"][2]
    command = dict(word=0, slot=0, scene_id=part["scene_id"], instance_count=1,
                   base_vertex=u["base_vertex"], first_index=part["first_index"],
                   index_count=part["index_count"])
    issued["commands"].append(command)
    if enabled:
        c = row["cluster_geometry"]
        bank, = c["roster"]["active"]
        limit, start, stride = 8192, 12288, 49152
        delta = start + c["roster"]["banks"]*stride - limit
        issued["camera_origins"] = dict(serial=serial, source_limit=limit, bank_base=start,
            stride=stride, material_delta=delta, object_count=4096, index_capacity=limit+2*delta,
            banks=[dict(bank=bank["bank"], object=bank["object"], first_serial=serial, material_owner=4098)])
        if bank["object"] == part["scene_id"]:
            command.update(first_index=start+delta, index_count=3)


def fixture(folder, enabled, reverse=False):
    clip_fixture(folder)
    (folder / "result.log").write_text("capture complete")
    plan = folder / "capture/clip.json"
    spec, = json.loads(plan.read_bytes())
    save(plan, [dict(spec, track_models=["home"])])
    info = json.loads((folder / "inputs.json").read_bytes())
    info["camera"]["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    info["args"].extend(["--virtual-geometry", "--shared-geometry", "--nanite-pages", "--nanite-lod",
                         "--cluster-view", "--cluster-models", "--no-model-lods", pair.CITY[enabled]])
    save(folder / "inputs.json", info)
    doc = json.loads((folder / "road.json").read_bytes())
    doc["command_line"] = ["app", "--sealed-rooms", "--measured-defaults", "--clip",
                           str(plan), *info["args"][2:], "--out", str(folder)]
    doc["build"].update(commit="a"*40, exe_sha256="b"*64)
    for n, row in enumerate(doc["frames"]):
        events = [[dict(sim_frame=0, state="Absent")],
                  [dict(sim_frame=2, state="Requested"), dict(sim_frame=4, state="Queued"),
                   dict(sim_frame=5, state="Resident")], []]
        m = dict(id="home", record="house", source="front.glb", revision="c"*64, group=2,
                 state="Resident" if n else "Absent", changes=events[n], ready=bool(n), detailed=n == 2,
                 center=[1, 0, 0], radius_m=4, cell_entry=23, district_chunk_entry=82,
                 cell_commands=1, district_chunk_commands=0)
        select(m, (1, 5 | 127 << 8, 0)[n])
        if reverse:
            m.update(changes=[dict(sim_frame=0, state="Resident")] if n == 0 else [],
                     ready=True, detailed=n == 0, state="Resident",
                     cell_commands=int(n != 2), district_chunk_commands=int(n == 2))
            select(m, (0, 5 | 127 << 8, 2)[n])
        row["tracked_models"] = dict(view_gated=True, models=[m],
            camera_view_proj=[[int(i == j) for i in range(4)] for j in range(4)],
            far_commands=dict(status="measured", capacity=8, culled_list_count=1, issued_prefix=1,
                              above_bound=0, in_frustum=3, occluded=2))
        serial = 12 + row["sim_frame"]
        stamp = dict(submitted_serial=serial, consumed_serial=serial)
        ray = dict(resident_models=0, resident_triangles=0, published=0, retired=0, pending=0,
                   unsupported=0, disabled=1, cancelled=0)
        common = dict(ray_models=ray, camera=enabled, camera_fallback=None, model_pages_enabled=enabled)
        roster = dict(common, active=[], banks=16, static_clusters=0, bank_clusters=128,
                      bank_pages=13, cluster_capacity=2048)
        cover = dict(common, parked=False, active=[], frame=dict(stamp, diagnostics=True),
                     active_model_owners=0, active_models_without_ray_export=0)
        runtime = dict(feedback=dict(stamp, state="measured", source_serial=serial, source_shading_active=True))
        row["cluster_geometry"] = c = dict(stamp, shared_geometry=True, roster=roster, bank_sources=[],
            nanite_pages=dict(applied=True, nanite_lod=True, runtime=runtime, coverage=cover),
            visible=0, visible_samples=[])
        if enabled and n == (0 if reverse else 2):
            model(row, serial, False)
            cover.update(active_model_owners=1, active_models_without_ray_export=1)
            for a in (cover, roster):
                a["active"][0].update(pages=0, resident_pages=0, ray_model_triangles=None)
            roster["active"][0]["model_cook"]["path"] = "exact_replay"
            c["visible_samples"][0].update(min=[4, 0, -1], max=[6, 1, 1])
            c["rejected_samples"] = [dict(id=0, object=22, reason="outside frustum")]
        capture_parts(row, enabled, serial)
    save(folder / "road.json", doc)
    return doc


class HlodPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = (Path(tmp.name) / name for name in ("on", "off"))
        self.a, self.b = fixture(self.on, True), fixture(self.off, False)

    def check(self):
        save(self.on / "road.json", self.a)
        save(self.off / "road.json", self.b)
        return pair.verify(self.on, self.off)

    def test_issued_far_to_sampled_near_with_fade(self):
        result = self.check()
        self.assertEqual(result["state"], "observed")
        self.assertIsNone(result["silhouette_match"])
        home = result["clips"]["road"]["models"]["home"]
        self.assertEqual(home["views"]["cold_far"]["entries"], {"cell": 23})
        self.assertEqual(home["views"]["fade"]["share_u8"], 127)
        step, = home["transitions"]
        self.assertEqual((step["before"]["tick"], step["after"]["tick"]), (0, 12))
        self.assertEqual(step["after"]["sample"]["level"], "pinned")

    def test_near_to_district(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, off = Path(tmp) / "on", Path(tmp) / "off"
            fixture(on, True, reverse=True)
            fixture(off, False, reverse=True)
            home = pair.verify(on, off)["clips"]["road"]["models"]["home"]
        step, = home["transitions"]
        self.assertEqual(step["direction"], "near_to_far")
        self.assertEqual(step["after"]["entries"], {"district_chunk": 82})

    def test_shared_entries_count_once_and_cannot_conflict(self):
        t = self.a["frames"][0]["tracked_models"]
        m, = t["models"]
        self.assertTrue(pair.issued(t["far_commands"], [m, dict(m)], set()))
        for other in (dict(m, cell_commands=0), dict(m, cell_entry=44), dict(m, cell_commands=2)):
            with self.assertRaises(ValueError):
                pair.issued(t["far_commands"], [m, other], set())

    def test_footprint_fade_and_wrong_entry_cannot_supply_far(self):
        original = deepcopy(self.b)
        for missing in ("footprint", "other", "district", "dual"):
            with self.subTest(missing=missing):
                self.b = deepcopy(original)
                m = self.b["frames"][0]["tracked_models"]["models"][0]
                if missing == "footprint":
                    select(m, 0)
                elif missing == "other":
                    m.update(cell_commands=0, district_chunk_commands=1)
                else:
                    select(m, 2 if missing == "district" else 3 | 77 << 8)
                self.assertEqual(self.check()["state"], "incomplete")

    def test_issued_neighbour_and_fade_both_fail_without_matched_far(self):
        for doc in (self.a, self.b):
            m = doc["frames"][0]["tracked_models"]["models"][0]
            m.update(cell_commands=0, district_chunk_commands=1)
        result = self.check()
        self.assertEqual(result["state"], "incomplete")
        report = result["clips"]["road"]["models"]["home"]
        self.assertEqual(report["routes"]["enabled"]["far_unissued"], 1)
        self.assertIn("fade", report["views"])
        self.assertFalse(report["transitions"])
        for doc in (self.a, self.b):
            select(doc["frames"][0]["tracked_models"]["models"][0], 0)
        result = self.check()
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("footprint", result["clips"]["road"]["models"]["home"]["views"])

    def test_skipped_or_overflowing_frame_is_a_gap_even_away_from_transition(self):
        tracked = self.b["frames"][1]["tracked_models"]
        tracked["far_commands"].update(capacity=1, culled_list_count=2, issued_prefix=1,
                                       in_frustum=4, above_bound=1)
        self.assertEqual(self.check()["state"], "incomplete")
        for status in ("not_issued", "ambiguous"):
            tracked["far_commands"] = dict(status=status, calls=0 if status == "not_issued" else 2)
            tracked["models"][0].update(cell_commands=None, district_chunk_commands=None)
            self.assertEqual(self.check()["state"], "incomplete")

    def test_registration_without_sample_cannot_supply_near(self):
        c = self.a["frames"][2]["cluster_geometry"]
        c.update(visible_samples=[], visible=0)
        self.assertEqual(self.check()["state"], "incomplete")

    def test_reject_changed_sources_stale_clocks_and_inconsistent_selections(self):
        original = deepcopy(self.b)
        for edit in (lambda t: t.update(camera_view_proj=[[0]*4]*4),
                     lambda t: t["camera_view_proj"][0].__setitem__(1, 3),
                     lambda t: t["models"][0].update(cell_entry=50),
                     lambda t: t["models"][0].update(revision="f"*64),
                     lambda t: t["models"][0].update(near_fade=False),
                     lambda t: t["models"][0].update(share_u8=12),
                     lambda t: t["models"][0].update(footprint_selected=True),
                     lambda t: t["models"][0]["changes"][1].update(sim_frame=1),
                     lambda t: t["models"][0].update(changes=[]),
                     lambda t: t["far_commands"].update(issued_prefix=0),
                     lambda t: t["far_commands"].update(above_bound=1)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.b = deepcopy(original)
                edit(self.b["frames"][1]["tracked_models"])
                self.check()

    def test_invalid_offline_evidence_cannot_credit_a_different_camera(self):
        self.b["frames"][2]["cluster_geometry"]["nanite_pages"]["coverage"]["frame"]["submitted_serial"] -= 1
        with self.assertRaisesRegex(ValueError, "stale model camera coverage"):
            self.check()

    def test_different_model_upload_cannot_supply_near(self):
        c = self.a["frames"][2]["cluster_geometry"]
        c["roster"]["active"][0]["model_cook"]["asset"]["object"] = "1"*16
        c["nanite_pages"]["coverage"]["active"][0]["asset"]["object"] = "1"*16
        # A different model occupies this bank. The tracked placement is
        # elsewhere in the scene and retains its ordinary draw.
        capture_parts(self.a["frames"][2], True, c["submitted_serial"], offset=10)
        self.assertEqual(self.check()["state"], "incomplete")

    def test_reject_mismatched_native_inputs_and_controls(self):
        self.b["build"]["exe_sha256"] = "d"*64
        with self.assertRaises(ValueError):
            self.check()
        self.b = deepcopy(self.a)
        with self.assertRaises(ValueError):
            self.check()

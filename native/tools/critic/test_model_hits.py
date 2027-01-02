"""Paired native clip fixtures for the camera page to ray hit join."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import model_hits as check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_card_receipts import motion
from test_light_receipts import save


def rays(row):
    return row["lumen_evidence"]["surface_cache"]["counters"]["nanite_models"]


def upload(key, group, active, offset=0):
    # Different allocations on the two arms. Part 0 is ray-only, part 1
    # represents blended glass and parts 2 and 3 have camera registrations.
    base = 990 + offset + (0 if active else 300)
    scene = 20 + offset + (0 if active else 30)
    u = dict(object=key, base_index=base, base_object=scene, base_vertex=base + 90, parts=[])
    span = 0
    for i, (n, material, original) in enumerate(((3, 9, None), (6, 10, None),
                                               (6, 99, 17), (6, 102, 18), (18, 103, None))):
        u["parts"].append(dict(part=i, scene_id=scene+i, group=group, resolved_material=material,
                               registered_original_material=original if active else None,
                               first_index=base+span, index_offset=span, index_count=n,
                               upload_sha256=None if i == 1 else "abcef"[i]*64,
                               exclusion="blended" if i == 1 else None))
        span += n
    return u


SOURCE_LIMIT, BANK_BASE, BANK_STRIDE = 8192, 12288, 49152
MATERIAL_DELTA = BANK_BASE + 16*BANK_STRIDE - SOURCE_LIMIT


def origin(bank, obj, owner):
    return dict(bank=bank, object=obj, first_serial=7, material_owner=owner)


def issued(u, active):
    p = u["parts"][2]
    # Both cameras submit the same source part, even when the control
    # rediscovers it in the late opaque list under a different scene ID.
    word = 0 if active else 10
    command = dict(word=word, slot=1, scene_id=p["scene_id"], instance_count=1,
                   index_count=3 if active else p["index_count"],
                   first_index=BANK_BASE+MATERIAL_DELTA if active else p["first_index"],
                   base_vertex=u["base_vertex"])
    return dict(status="measured", lists=[dict(word=word, count=2, bound=3, copied=3)], commands=[command])


def clip(folder, enabled):
    motion(folder, True)
    (folder / "result.log").write_text("capture complete\n")
    info = json.loads((folder / "inputs.json").read_bytes())
    info["args"].extend(["--virtual-geometry", "--shared-geometry", "--cluster-view",
                         "--nanite-lod", "--nanite-pages", "--nanite-city" if enabled else "--no-nanite-city"])
    save(folder / "inputs.json", info)
    doc = json.loads((folder / "road.json").read_bytes())
    args = info["args"].copy()
    args[args.index("--clip")+1] = str(folder / info["camera"]["path"])
    doc["command_line"] = ["eo-app", "--measured-defaults", *args, "--out", str(folder)]
    doc["build"].update(commit="a"*40, exe_sha256="c"*64)
    lo, hi = [0., 0., -4.], [1., 1., -3.]
    raw = check.feedback.CLUSTER.pack(*lo, 0, *hi, 24., 0, 3, 0, 6, 0, 0, 0, 0)
    bank = dict(first_serial=7, bank=0, source="Model", object=22)
    identity = dict(object="a"*16, original_material=17, resolved_material=99, part=2)
    asset = dict(identity, source="facade.glb", scene_id=22, revision="d"*64, first_index=999,
                 index_count=6, upload_sha256="c"*64, material_matches=True)
    source = dict(bank, tile=20, clusters_le=raw.hex(), pinned_bytes=12, page_bytes=[8],
                  sha256=hashlib.sha256(raw + struct.pack("<2I", 12, 8)).hexdigest())
    for i, row in enumerate(doc["frames"]):
        counters = row["lumen_evidence"]["surface_cache"]["counters"]
        counters["nanite_models"] = dict(hits=0, slot_plus_one=0, geometry=0)
        if not enabled:
            continue
        rays(row).update(hits=2, slot_plus_one=8 + i, geometry=1, witness=dict(
            base=20, object=22, publication=4, custom=912, tlas_slot=7+i, geometry=1,
            camera_parent_offered=True,
            ray_owner=dict(group=2, build_serial=131, geometry_updates=0, mask=61,
                           active_models=1, active_boxes=0, triangles=11,
                           first_index=999, index_count=6, material=99)))
        serial = 73 + row["sim_frame"]
        stamp = dict(submitted_serial=serial, consumed_serial=serial)
        model = dict(bank, clusters=1, pages=1, resident_pages=1, ray_model_triangles=11)
        ray = dict(resident_models=1, resident_triangles=11, published=4, retired=3, unsupported=0,
                   pending=0, disabled=0, cancelled=0)
        common = dict(ray_models=ray, model_pages_enabled=True, camera=True, camera_fallback=None)
        roster = dict(common, active=[dict(model, tile=20, model_cook=dict(asset=asset, path="paged"))],
                      banks=16, static_clusters=0, bank_clusters=128, bank_pages=13, cluster_capacity=2048)
        coverage = dict(common, parked=False, active_model_owners=1, active_models_without_ray_export=0,
                        active=[dict(model, registered=True, owner=20, asset=identity)],
                        frame=dict(stamp, diagnostics=True))
        runtime = dict(feedback=dict(stamp, state="measured", source_serial=serial, source_shading_active=True))
        level = "fine" if i else "fallback"
        projected = check.feedback.camera(doc, row, doc["height"])(lo, hi, True) * 24.
        row["cluster_geometry"] = dict(stamp, roster=roster, shared_geometry=True, bank_sources=[source] if not i else [],
            nanite_pages=dict(coverage=coverage, runtime=runtime, nanite_lod=True, applied=True),
            visible=1, fine=int(bool(i)), fallback=int(not i), kit_fine=0, kit_visible=0,
            visible_samples=[dict(id=0, object=22, min=lo, max=hi, error_px=projected, level=level)])
    save(folder / "road.json", doc)
    return json.loads((folder / "road.json").read_bytes())


class ModelHits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / n for n in ("on", "off")]
        self.doc = clip(self.on, True)
        self.control = clip(self.off, False)

    def tracked_pair(self):
        key = hashlib.sha256(b"placement-A").digest()[:8][::-1].hex()
        track = dict(id="house", group=2, record="placement-A", source="facade.glb",
                     revision="d"*64, state="Resident", ready=True, near_selected=True,
                     detailed=True, near_fade=False)
        for folder, doc in ((self.on, self.doc), (self.off, self.control)):
            plan = folder / "capture/clip.json"
            spec, = json.loads(plan.read_bytes())
            save(plan, [dict(spec, track_models=["house"])])
            info = json.loads((folder / "inputs.json").read_bytes())
            info["camera"]["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
            save(folder / "inputs.json", info)
            for row in doc["frames"]:
                matrix = [[float(i == j) for i in range(4)] for j in range(4)]
                row["near"] = 0.1
                row["camera_projection"] = dict(near=0.1, view_projection_columns=matrix)
                u = upload(key, 2, folder == self.on)
                row["tracked_models"] = dict(camera_view_proj=deepcopy(matrix),
                                             opaque_draws=issued(u, folder == self.on),
                                             models=[dict(track, upload=u)])
                if folder == self.off:
                    ray = dict(resident_models=0, resident_triangles=0, published=0, retired=0,
                               pending=0, unsupported=0, disabled=1, cancelled=0)
                    off = dict(ray_models=ray, model_pages_enabled=False, camera=False, active=[])
                    row["cluster_geometry"] = dict(roster=off, nanite_pages=dict(coverage=off))
                    continue
                c = row["cluster_geometry"]
                row["tracked_models"]["opaque_draws"]["camera_origins"] = dict(
                    serial=c["submitted_serial"], source_limit=SOURCE_LIMIT, bank_base=BANK_BASE,
                    stride=BANK_STRIDE, material_delta=MATERIAL_DELTA, object_count=4096,
                    index_capacity=SOURCE_LIMIT+2*MATERIAL_DELTA, banks=[origin(0, 22, 4098), origin(1, 23, 0)])
                # The second active part is registered but not present in the camera sample.
                c["rejected_samples"] = [dict(id=128, object=23, reason="outside frustum")]
                for report, field in ((c["roster"], "model_cook"), (c["nanite_pages"]["coverage"], None)):
                    parts = report["active"]
                    parts.append(dict(deepcopy(parts[0]), bank=1, object=23))
                    a, b = [p[field]["asset"] if field else p["asset"] for p in parts]
                    a["object"] = b["object"] = key
                    b.update(part=3, original_material=18, resolved_material=102)
                    if field:
                        b.update(scene_id=23, first_index=1005, upload_sha256="e"*64)
                if c["bank_sources"]:
                    c["bank_sources"].append(dict(c["bank_sources"][0], bank=1, object=23))
            save(folder / "road.json", doc)

    def test_joint_registration_for_two_parts_without_claiming_pixel_coverage(self):
        self.tracked_pair()
        result = check.verify(self.on, self.off)
        self.assertEqual(result["registration_state"], "observed")
        self.assertTrue(result["paired_ray_transition"])
        self.assertEqual(result["state"], "observed")
        house = result["clips"]["road"]["tracked_models"]["house"]
        self.assertEqual(house["visible_parts"], [2])
        self.assertEqual(house["ordinary_parts"], [2])
        self.assertEqual(house["unmatched_parts"], [])
        paired, = house["paired_commands"]
        self.assertEqual(paired["part"], 2)
        self.assertEqual(paired["enabled"]["scene_id"], 22)
        self.assertEqual(paired["ordinary"]["scene_id"], 52)
        self.assertEqual(paired["ordinary"]["first_index"], 1299)
        self.assertEqual(house["paired_frames"], 3)
        uploaded = house["paired_upload_parts"]
        self.assertEqual([p["part"] for p in uploaded], list(range(5)))
        self.assertEqual(uploaded[1]["exclusion"], "blended")
        self.assertIsNone(uploaded[1]["upload_sha256"])
        self.assertEqual(uploaded[2]["upload_sha256"], "c"*64)
        first, second = house["parts"]
        self.assertEqual([first["part"], second["part"]], [2, 3])
        self.assertEqual((second["original_material"], second["resolved_material"]), (18, 102))
        self.assertEqual(first["camera_sample"]["scene_id"], 22)
        self.assertIsNone(second["camera_sample"])

    @staticmethod
    def ordinary_sibling(row):
        tracked = row["tracked_models"]
        up = tracked["models"][0]["upload"]
        part = up["parts"][4]
        commands = tracked["opaque_draws"]["commands"]
        command = dict(commands[0], slot=0, scene_id=part["scene_id"], first_index=part["first_index"],
                       index_count=part["index_count"], base_vertex=up["base_vertex"])
        commands.append(command)
        return command

    def test_active_unbanked_draw_must_use_its_own_full_original_range(self):
        self.tracked_pair()
        for change in (dict(first_index=999), dict(first_index=BANK_BASE), dict(index_count=0),
                       dict(index_count=3), dict(base_vertex=4), dict(scene_id=21)):
            doc = deepcopy(self.doc)
            self.ordinary_sibling(doc["frames"][0]).update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(doc, self.control, ["house"])

    def test_unbanked_fallback_requires_original_submissions_on_the_same_pair(self):
        self.tracked_pair()
        result = check.verify(self.on, self.off)
        self.assertEqual(result["fallback_state"], "unobserved")
        self.assertEqual(result["registration_state"], "observed")
        self.ordinary_sibling(self.doc["frames"][0])
        self.ordinary_sibling(self.control["frames"][1])
        save(self.on / "road.json", self.doc)
        save(self.off / "road.json", self.control)
        result = check.verify(self.on, self.off)
        tracked = result["clips"]["road"]["tracked_models"]["house"]
        self.assertEqual(result["fallback_state"], "incomplete")
        self.assertEqual(tracked["unmatched_fallback_parts"], [4])
        self.assertEqual(tracked["paired_fallback_commands"], [])
        self.assertEqual(result["registration_state"], "incomplete")
        self.assertTrue(result["paired_ray_transition"])
        self.ordinary_sibling(self.doc["frames"][1])
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        self.assertEqual((result["fallback_state"], result["registration_state"]), ("observed", "observed"))
        tracked = result["clips"]["road"]["tracked_models"]["house"]
        self.assertEqual(tracked["visible_parts"], [2])
        self.assertEqual([p["part"] for p in tracked["paired_commands"]], [2])
        pair, = tracked["paired_fallback_commands"]
        self.assertEqual((pair["part"], pair["resolved_material"], pair["upload_sha256"]), (4, 103, "f"*64))
        self.assertEqual((pair["enabled"]["scene_id"], pair["ordinary"]["scene_id"]), (24, 54))
        self.assertEqual((pair["enabled"]["first_index"], pair["ordinary"]["first_index"]), (1011, 1311))

    def test_missing_or_partial_active_draw_cannot_certify_an_ordinary_sibling(self):
        self.tracked_pair()
        self.ordinary_sibling(self.control["frames"][0])
        for case in ("missing", "no_origin", "copy_budget"):
            doc = deepcopy(self.doc)
            row = doc["frames"][0]
            receipt = row["tracked_models"]["opaque_draws"]
            if case != "missing":
                self.ordinary_sibling(row)
            if case == "copy_budget":
                receipt["status"] = "copy_budget"
                receipt["lists"][0].update(count=3, copied=2)
            if case == "no_origin":
                del receipt["camera_origins"]
            tracked = check.compare(doc, self.control, ["house"])["tracked_models"]["house"]
            with self.subTest(case=case):
                self.assertEqual(tracked["paired_fallback_commands"], [])
                self.assertEqual(tracked["unmatched_fallback_parts"], [4])

    def test_same_checkout_cannot_hide_a_different_binary_or_default_prefix(self):
        self.tracked_pair()
        for edit in (lambda d: d["build"].update(commit="f"*40),
                     lambda d: d["build"].update(exe_sha256="f"*64),
                     lambda d: d["command_line"].insert(1, "--different-default"),
                     lambda d: d["command_line"].__setitem__(-1, "/stale/clip")):
            other = deepcopy(self.control)
            edit(other)
            save(self.off / "road.json", other)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.verify(self.on, self.off)

    def test_selection_and_upload_without_actual_commands_are_incomplete(self):
        self.tracked_pair()
        for change in ("no_receipt", "not_issued", "empty", "copy_budget", "no_active", "zero_cut"):
            doc, control = deepcopy(self.doc), deepcopy(self.control)
            target = doc if change in ("no_active", "zero_cut") else control
            for row in target["frames"]:
                tracked = row["tracked_models"]
                issued = tracked["opaque_draws"]
                if change == "no_receipt":
                    del tracked["opaque_draws"]
                elif change == "not_issued":
                    tracked["opaque_draws"] = dict(status="not_issued")
                elif change == "copy_budget":
                    issued["status"] = "copy_budget"
                    issued["lists"][0].update(count=3, copied=2)
                elif change == "zero_cut":
                    issued["commands"][0].update(index_count=0, base_vertex=0)
                else:
                    issued["commands"].clear()
            save(self.on / "road.json", doc)
            save(self.off / "road.json", control)
            with self.subTest(change=change):
                result = check.verify(self.on, self.off)
                house = result["clips"]["road"]["tracked_models"]["house"]
                self.assertEqual(house["paired_frames"], 3)
                self.assertEqual(house["paired_commands"], [])
                self.assertEqual(house["unmatched_parts"], [] if change == "zero_cut" else [2])
                self.assertEqual(house["zero_length_only"], [2] if change == "zero_cut" else [])
                self.assertEqual(result["registration_state"], "incomplete")
                self.assertFalse(result["paired_ray_transition"])
                self.assertEqual(result["state"], "incomplete")

    def test_ordinary_draw_must_be_issued_for_this_part_under_the_real_bound(self):
        self.tracked_pair()
        for change in (dict(word=28), dict(slot=2), dict(slot=True), dict(instance_count=2),
                       dict(first_index=999), dict(base_vertex=1), dict(index_count=3),
                       dict(index_count=0), dict(scene_id=51), dict(scene_id=52+40)):
            other = deepcopy(self.control)
            other["frames"][0]["tracked_models"]["opaque_draws"]["commands"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(self.doc, other, ["house"])
        for change in ("duplicate_object", "duplicate_list", "transparent", "outside_bound",
                       "overclaimed", "stale", "copy_overrun"):
            other = deepcopy(self.control)
            frame = other["frames"][1]["tracked_models"]["opaque_draws"]
            lane, cmd = frame["lists"][0], frame["commands"][0]
            if change == "duplicate_object":
                frame["commands"].append(dict(cmd, slot=0))
            elif change == "duplicate_list":
                frame["lists"].append(dict(lane))
            elif change == "transparent":
                lane["word"] = cmd["word"] = 1
            elif change == "outside_bound":
                lane.update(bound=1, copied=1)
            elif change == "overclaimed":
                lane.update(count=3, copied=2)
            elif change == "stale":
                frame["status"] = "not_issued"
            else:
                lane.update(copied=4)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(self.doc, other, ["house"])

    def test_an_ordinary_draw_of_a_sibling_cannot_stand_in_for_the_requested_part(self):
        self.tracked_pair()
        for row in self.control["frames"]:
            t = row["tracked_models"]
            p = t["models"][0]["upload"]["parts"][3]
            t["opaque_draws"]["commands"][0].update(scene_id=p["scene_id"], first_index=p["first_index"])
        house = check.compare(self.doc, self.control, ["house"])["tracked_models"]["house"]
        self.assertEqual(house["ordinary_parts"], [3])
        self.assertEqual(house["unmatched_parts"], [2])
        self.assertTrue(house["gaps"])

    def test_a_later_command_cannot_certify_the_previous_transition(self):
        self.tracked_pair()
        self.control["frames"][0]["tracked_models"]["opaque_draws"]["commands"].clear()
        save(self.off / "road.json", self.control)
        result = check.verify(self.on, self.off)
        self.assertEqual(result["registration_state"], "observed")
        self.assertFalse(result["paired_ray_transition"])
        self.assertEqual(result["state"], "incomplete")
        paired, = result["clips"]["road"]["tracked_models"]["house"]["paired_commands"]
        self.assertEqual(paired["tick"], self.doc["frames"][1]["sim_frame"])

    def test_positive_second_camera_command_needs_its_own_ordinary_submission(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            c["rejected_samples"].clear()
            sample = c["visible_samples"][0]
            c["visible_samples"].append(dict(sample, id=128, object=23))
            c["visible"] += 1
            c[sample["level"]] += 1
            commands = row["tracked_models"]["opaque_draws"]["commands"]
            commands.append(dict(commands[0], scene_id=23, first_index=BANK_BASE+BANK_STRIDE, slot=0, index_count=0))
        house = check.compare(self.doc, self.control, ["house"])["tracked_models"]["house"]
        self.assertEqual(house["zero_length_only"], [3])
        self.assertEqual([r["part"] for r in house["paired_commands"]], [2])
        self.assertFalse(house["gaps"])
        self.doc["frames"][1]["tracked_models"]["opaque_draws"]["commands"][1]["index_count"] = 3
        house = check.compare(self.doc, self.control, ["house"])["tracked_models"]["house"]
        self.assertEqual(house["unmatched_parts"], [3])
        self.assertTrue(house["gaps"])
        commands = self.control["frames"][1]["tracked_models"]["opaque_draws"]["commands"]
        commands.append(dict(commands[0], scene_id=53, slot=0, first_index=1305))
        house = check.compare(self.doc, self.control, ["house"])["tracked_models"]["house"]
        self.assertEqual([r["part"] for r in house["paired_commands"]], [2, 3])
        self.assertFalse(house["gaps"])

    def test_selected_camera_cannot_use_the_original_model_range(self):
        self.tracked_pair()
        for edit in (dict(first_index=999), dict(first_index=1002), dict(first_index=1005), dict(index_count=9)):
            doc = deepcopy(self.doc)
            doc["frames"][1]["tracked_models"]["opaque_draws"]["commands"][0].update(edit)
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "ordinary geometry"):
                check.compare(doc, self.control, ["house"])

    def test_active_draw_must_use_its_own_assembly_or_material_range(self):
        self.tracked_pair()
        for first in (0, 99999, BANK_BASE, BANK_BASE+MATERIAL_DELTA+3,
                      BANK_BASE+BANK_STRIDE, BANK_BASE+BANK_STRIDE+MATERIAL_DELTA):
            doc = deepcopy(self.doc)
            draw = doc["frames"][0]["tracked_models"]["opaque_draws"]
            draw["commands"][0].update(first_index=first)
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, "camera output"):
                check.compare(doc, self.control, ["house"])
        # A fallback can keep the assembly range while a different bank is shaded.
        draw = self.doc["frames"][0]["tracked_models"]["opaque_draws"]
        draw["commands"][0].update(first_index=BANK_BASE)
        a, b = draw["camera_origins"]["banks"]
        a["material_owner"], b["material_owner"] = 0, 4098
        result = check.compare(self.doc, self.control, ["house"])
        paired, = result["tracked_models"]["house"]["paired_commands"]
        self.assertEqual(paired["enabled"]["origin"]["material_owner"], 0)
        self.assertEqual(result["counts"]["paired_transitions"], 1)
        draw["commands"].append(dict(draw["commands"][0], slot=0, scene_id=23))
        with self.assertRaisesRegex(ValueError, "camera output"):
            check.compare(self.doc, self.control, ["house"])

    def test_active_bank_layout_and_owner_must_belong_to_this_draw(self):
        self.tracked_pair()
        for edit in (lambda t: t.update(serial=1), lambda t: t.update(stride=0),
                     lambda t: t.update(material_delta=3), lambda t: t.update(index_capacity=4096),
                     lambda t: t["banks"][0].update(first_serial=8),
                     lambda t: t["banks"][0].update(object=23),
                     lambda t: t["banks"][0].update(material_owner=30),
                     lambda t: t["banks"][1].update(material_owner=4098),
                     lambda t: t["banks"].append(dict(t["banks"][0])),
                     lambda t: t["banks"].pop()):
            doc = deepcopy(self.doc)
            edit(doc["frames"][0]["tracked_models"]["opaque_draws"]["camera_origins"])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.compare(doc, self.control, ["house"])
        self.control["frames"][0]["tracked_models"]["opaque_draws"]["camera_origins"] = {}
        with self.assertRaisesRegex(ValueError, "ordinary control"):
            check.compare(self.doc, self.control, ["house"])

    def test_legacy_commands_cannot_prove_camera_origin_or_ray_transition(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            del row["tracked_models"]["opaque_draws"]["camera_origins"]
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        self.assertEqual(result["state"], "incomplete")
        self.assertFalse(result["paired_ray_transition"])
        self.assertEqual(result["clips"]["road"]["tracked_models"]["house"]["paired_commands"], [])

    def test_ordinary_upload_must_match_drawn_rejected_glass_and_unregistered_siblings(self):
        self.tracked_pair()
        for part, edit in ((0, dict(upload_sha256="7"*64)), (1, dict(resolved_material=77)),
                           (1, dict(upload_sha256="2"*64)), (1, dict(registered_original_material=2)),
                           (2, dict(upload_sha256=None)), (2, dict(resolved_material=33)),
                           (3, dict(upload_sha256="7"*64)), (3, dict(registered_original_material=19)),
                           (4, dict(index_count=15)), (4, dict(index_offset=22)),
                           (4, dict(exclusion="blended", upload_sha256=None))):
            other = deepcopy(self.control)
            other["frames"][0]["tracked_models"]["models"][0]["upload"]["parts"][part].update(edit)
            with self.subTest(part=part, edit=edit), self.assertRaises(ValueError):
                check.compare(self.doc, other, ["house"])
        other = deepcopy(self.control)
        other["frames"][0]["tracked_models"]["models"][0]["upload"]["parts"].pop()
        with self.assertRaisesRegex(ValueError, "upload parts"):
            check.compare(self.doc, other, ["house"])

    def test_upload_missing_or_unavailable_cannot_certify_the_transition(self):
        self.tracked_pair()
        for side in ("enabled", "ordinary"):
            doc, control = deepcopy(self.doc), deepcopy(self.control)
            frames = (doc if side == "enabled" else control)["frames"]
            frames[0]["tracked_models"]["models"][0]["upload"] = None
            save(self.on / "road.json", doc)
            save(self.off / "road.json", control)
            result = check.verify(self.on, self.off)
            house = result["clips"]["road"]["tracked_models"]["house"]
            self.assertEqual(house["missing_uploads"], {side: 1})
            self.assertEqual(house["paired_frames"], 2)
            self.assertEqual(result["registration_state"], "incomplete")
            self.assertEqual(result["ray_state"], "observed")
            self.assertFalse(result["paired_ray_transition"])
        for folder, doc in ((self.on, self.doc), (self.off, self.control)):
            for row in doc["frames"]:
                del row["tracked_models"]["models"][0]["upload"]
                del row["camera_projection"]
            save(folder / "road.json", doc)
        result = check.verify(self.on, self.off)
        self.assertEqual(result["state"], "incomplete")
        self.assertEqual(result["clips"]["road"]["tracked_models"]["house"]["paired_upload_parts"], [])

    def test_registered_bank_must_match_current_upload_and_material(self):
        self.tracked_pair()
        for change in ("address", "scene", "original", "group", "digest", "range", "placement", "evicted"):
            doc = deepcopy(self.doc)
            model = doc["frames"][0]["tracked_models"]["models"][0]
            u = model["upload"]
            if change == "address":
                u["base_index"] += 3
                for p in u["parts"]:
                    p["first_index"] += 3
            elif change == "scene":
                u["base_object"] += 60
                for p in u["parts"]:
                    p["scene_id"] += 60
            elif change == "original":
                u["parts"][2]["registered_original_material"] = None
            elif change == "group":
                u["parts"][3]["group"] += 1
            elif change == "digest":
                u["parts"][2]["upload_sha256"] = "8"*64
            elif change == "range":
                u["parts"][2]["index_offset"] -= 3
                u["parts"][2]["first_index"] -= 3
            elif change == "placement":
                u["object"] = "8"*16
            else:
                model.update(state="Absent", ready=False, near_selected=False)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(doc, self.control, ["house"])

    def test_unavailable_active_camera_cannot_supply_a_matched_upload_frame(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            del row["cluster_geometry"]
            rays(row).clear()
            rays(row).update(hits=0, slot_plus_one=0, geometry=0)
        out = check.compare(self.doc, self.control, ["house"])["tracked_models"]["house"]
        self.assertTrue(out["gaps"])
        self.assertEqual(out["paired_frames"], 0)
        self.assertEqual(out["paired_upload_parts"], [])

    def test_tracked_projection_and_ray_geometry_use_current_receipts(self):
        self.tracked_pair()
        for change in ("matrix", "lens", "tick", "geometry", "triangle_count"):
            doc = deepcopy(self.doc)
            row = doc["frames"][0]
            if change == "matrix":
                row["tracked_models"]["camera_view_proj"][1][2] = 0.01
            elif change == "lens":
                row["camera_projection"]["near"] = row["near"] = 0.02
            elif change == "tick":
                row["sim_frame"] += 1
            elif change == "geometry":
                # The BLAS skips part 1 (glass), so part 2 must be geometry 1.
                rays(row)["geometry"] = rays(row)["witness"]["geometry"] = 2
            else:
                # A shared camera + ray count error cannot override the upload.
                c = row["cluster_geometry"]
                for report in (c["roster"], c["nanite_pages"]["coverage"]):
                    report["ray_models"]["resident_triangles"] = 10
                    for bank in report["active"]:
                        bank["ray_model_triangles"] = 10
                rays(row)["witness"]["ray_owner"]["triangles"] = 10
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "tracked|ray triangle"):
                check.compare(doc, self.control, ["house"])

    def test_registered_but_never_submitted_does_not_prove_camera_coverage(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            c["rejected_samples"].append(dict(id=0, object=22, reason="outside frustum"))
            c.update(visible_samples=[], visible=0, fine=0, fallback=0)
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        house = result["clips"]["road"]["tracked_models"]["house"]
        self.assertEqual(house["visible_parts"], [])
        self.assertEqual(len(house["parts"]), 2)
        self.assertEqual(result["registration_state"], "incomplete")
        self.assertEqual(result["state"], "incomplete")

    def test_a_missing_or_contradictory_sibling_decision_is_not_hidden(self):
        self.tracked_pair()
        c = self.doc["frames"][1]["cluster_geometry"]
        saved = c.pop("rejected_samples")
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        self.assertTrue(result["paired_ray_transition"])
        self.assertEqual(result["registration_state"], "incomplete")
        for claim in (dict(id=0, object=22), dict(id=128, object=22), dict(id=129, object=23)):
            c["rejected_samples"] = [dict(saved[0], **claim)]
            with self.subTest(claim=claim), self.assertRaisesRegex(ValueError, "rejected camera"):
                check.compare(self.doc, self.control, ["house"])

    def test_visible_sibling_must_have_its_own_material_registration(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            c["roster"]["active"].append(dict(c["roster"]["active"][0], object=24, bank=2,
                                               model_cook=dict(asset=None, path="paged")))
            cover = c["nanite_pages"]["coverage"]["active"]
            cover.append(dict(cover[0], object=24, bank=2, asset=None, registered=False))
            row["tracked_models"]["opaque_draws"]["camera_origins"]["banks"].append(origin(2, 24, 0))
            if c["bank_sources"]:
                c["bank_sources"].append(dict(c["bank_sources"][0], object=24, bank=2))
            sample = c["visible_samples"][0]
            c["visible_samples"].append(dict(sample, id=256, object=24))
            c["visible"] += 1
            c[sample["level"]] += 1
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        house = result["clips"]["road"]["tracked_models"]["house"]
        self.assertEqual(house["visible_parts"], [2, 4])
        self.assertEqual([r["part"] for r in house["parts"]], [2, 3])
        self.assertTrue(result["paired_ray_transition"])
        self.assertEqual(result["registration_state"], "incomplete")
        self.assertEqual(result["state"], "incomplete")

    def test_unpaired_ordinary_selection_cannot_certify_parts_despite_a_ray_match(self):
        self.tracked_pair()
        for reason in ("missing", "requested", "far", "no_roster"):
            control = deepcopy(self.control)
            for row in control["frames"]:
                m = row["tracked_models"]["models"][0]
                if reason == "missing":
                    row.pop("tracked_models")
                elif reason == "requested":
                    m.update(state="Requested", ready=False, near_selected=False, upload=None)
                    row["tracked_models"]["opaque_draws"]["commands"].clear()
                elif reason == "far":
                    m.update(detailed=False, near_selected=False)
                else:
                    row.pop("cluster_geometry")
            save(self.off / "road.json", control)
            with self.subTest(reason=reason):
                result = check.verify(self.on, self.off)
                self.assertEqual(result["ray_state"], "observed")
                self.assertEqual(result["registration_state"], "incomplete")
                self.assertEqual(result["state"], "incomplete")
                self.assertEqual(result["clips"]["road"]["tracked_models"]["house"]["parts"], [])

    def test_a_different_instance_of_the_same_asset_cannot_supply_the_transition(self):
        self.tracked_pair()
        other = hashlib.sha256(b"placement-B").digest()[:8][::-1].hex()
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            coverage = c["nanite_pages"]["coverage"]
            coverage["active_model_owners"] = 2
            row["tracked_models"]["opaque_draws"]["camera_origins"]["banks"].append(origin(2, 32, 0))
            for report in (c["roster"], coverage):
                report["ray_models"].update(resident_models=2, resident_triangles=22, retired=2)
                part = dict(deepcopy(report["active"][0]), bank=2, object=32)
                if report is coverage:
                    part["owner"] = 30
                    part["asset"]["object"] = other
                else:
                    part["tile"] = 30
                    part["model_cook"]["asset"].update(object=other, scene_id=32, first_index=1500)
                report["active"].append(part)
            if c["bank_sources"]:
                c["bank_sources"].append(dict(c["bank_sources"][0], bank=2, object=32, tile=30))
            sample = c["visible_samples"][0]
            c["visible_samples"].append(dict(sample, id=256, object=32))
            c["visible"] += 1
            c[sample["level"]] += 1
            rays(row)["witness"].update(base=30, object=32)
            rays(row)["witness"]["ray_owner"].update(group=3, first_index=1500)
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        self.assertEqual(result["registration_state"], "observed")
        self.assertEqual(result["ray_state"], "incomplete")
        self.assertEqual(result["clips"]["road"]["examples"], [])
        self.assertEqual(result["clips"]["road"]["counts"]["unattributed_transitions"], 1)
        self.assertEqual(result["state"], "incomplete")

    def test_a_later_matched_frame_does_not_retroactively_pair_the_transition(self):
        self.tracked_pair()
        self.control["frames"][0]["tracked_models"]["models"][0].update(detailed=False, near_selected=False)
        save(self.off / "road.json", self.control)
        result = check.verify(self.on, self.off)
        self.assertEqual(result["registration_state"], "observed")
        self.assertEqual(result["ray_state"], "observed")
        self.assertFalse(result["paired_ray_transition"])
        self.assertEqual(result["state"], "incomplete")

    def test_untracked_clip_cannot_supply_a_tracked_page_transition(self):
        self.tracked_pair()
        for folder in (self.on, self.off):
            plan = folder / "capture/clip.json"
            spec, = json.loads(plan.read_bytes())
            other = dict(spec, name="park")
            del other["track_models"]
            save(plan, [other, spec])
            info = json.loads((folder / "inputs.json").read_bytes())
            info["camera"]["sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
            save(folder / "inputs.json", info)
            park = json.loads((folder / "road.json").read_bytes())
            park["name"] = "park"
            (folder / "park").mkdir()
            for row in park["frames"]:
                del row["tracked_models"]
                image = folder / row["file"]
                row["file"] = "park/" + image.name
                (folder / row["file"]).write_bytes(image.read_bytes())
            save(folder / "park.json", park)
        c = self.doc["frames"][0]["cluster_geometry"]
        c["visible_samples"][0]["level"] = "fine"
        c.update(fine=1, fallback=0)
        save(self.on / "road.json", self.doc)
        result = check.verify(self.on, self.off)
        self.assertTrue(result["clips"]["park"]["examples"])
        self.assertEqual(result["registration_state"], "observed")
        self.assertEqual(result["ray_state"], "incomplete")
        self.assertEqual(result["state"], "incomplete")

    def test_one_part_repeated_across_frames_is_not_a_multipart_model(self):
        self.tracked_pair()
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            c["roster"]["active"].pop()
            c["nanite_pages"]["coverage"]["active"].pop()
            row["tracked_models"]["opaque_draws"]["camera_origins"]["banks"].pop()
            c["rejected_samples"].clear()
            if c["bank_sources"]:
                c["bank_sources"].pop()
        save(self.on / "road.json", self.doc)
        self.assertEqual(check.verify(self.on, self.off)["registration_state"], "incomplete")

    def test_mismatched_placement_or_bindings_are_invalid(self):
        self.tracked_pair()
        for edit in (dict(id="other"), dict(revision="c"*64), dict(record="placement-B"),
                     dict(source="other.glb"), dict(group=3), dict(near_selected=False)):
            other = deepcopy(self.control)
            other["frames"][1]["tracked_models"]["models"][0].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.compare(self.doc, other, ["house"])
        for edit in (dict(source="different.glb"), dict(revision="c"*64),
                     dict(original_material=17), dict(original_material=16), dict(first_index=1003),
                     dict(object="f"*16)):
            doc = deepcopy(self.doc)
            for row in doc["frames"]:
                c = row["cluster_geometry"]
                c["roster"]["active"][1]["model_cook"]["asset"].update(edit)
                part = c["nanite_pages"]["coverage"]["active"][1]["asset"]
                part.update({k: v for k, v in edit.items() if k in part})
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.compare(doc, self.control, ["house"])

    def test_another_placement_of_the_same_source_needs_its_own_parts(self):
        self.tracked_pair()
        for doc in (self.doc, self.control):
            for row in doc["frames"]:
                tracks = row["tracked_models"]["models"]
                key = hashlib.sha256(b"placement-B").digest()[:8][::-1].hex()
                tracks.append(dict(tracks[0], id="next", record="placement-B", group=3,
                                   upload=upload(key, 3, doc is self.doc, 3000)))
        tracked = check.compare(self.doc, self.control, ["house", "next"])["tracked_models"]
        self.assertFalse(tracked["house"]["gaps"])
        self.assertTrue(tracked["next"]["gaps"])
        self.assertEqual(tracked["next"]["parts"], [])
        with self.assertRaisesRegex(ValueError, "invalid tracked model plan"):
            check.compare(self.doc, self.control, ["house", "house"])
        for change in ("index", "object"):
            doc = deepcopy(self.doc)
            u = doc["frames"][0]["tracked_models"]["models"][1]["upload"]
            if change == "index":
                u["base_index"] -= 3000
                for p in u["parts"]:
                    p["first_index"] -= 3000
            else:
                u["base_object"] -= 3000
                for p in u["parts"]:
                    p["scene_id"] -= 3000
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "overlapping tracked"):
                check.compare(doc, self.control, ["house", "next"])

    def test_unregistered_or_stale_ordinary_camera_cannot_substitute_for_a_match(self):
        self.tracked_pair()
        c = self.control["frames"][0]["cluster_geometry"]
        for info in (c["roster"], c["nanite_pages"]["coverage"]):
            info["camera"] = True
        with self.assertRaisesRegex(ValueError, "disabled control"):
            check.compare(self.doc, self.control, ["house"])
        for info in (c["roster"], c["nanite_pages"]["coverage"]):
            info["camera"] = False
        for row in self.doc["frames"]:
            c = row["cluster_geometry"]
            c["roster"]["active"][1]["model_cook"]["asset"] = None
            c["nanite_pages"]["coverage"]["active"][1].update(registered=False, asset=None)
        tracked = check.compare(self.doc, self.control, ["house"])["tracked_models"]
        self.assertTrue(tracked["house"]["gaps"])
        self.assertEqual(len(tracked["house"]["parts"]), 1)

    def test_revisited_clip_keeps_uploaded_geometry_and_materials(self):
        self.tracked_pair()
        catalog = {}
        check.compare(self.doc, self.control, ["house"], catalog)
        for change in (dict(upload_sha256="a"*64), dict(resolved_material=42)):
            doc = deepcopy(self.doc)
            for row in doc["frames"]:
                c = row["cluster_geometry"]
                c["roster"]["active"][0]["model_cook"]["asset"].update(change)
                if "resolved_material" in change:
                    c["nanite_pages"]["coverage"]["active"][0]["asset"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "binding changed"):
                check.compare(doc, self.control, ["house"], catalog)

    def test_same_part_and_page_survive_changing_tlas_slot(self):
        out = check.verify(self.on, self.off)
        self.assertEqual(out["state"], "observed")
        self.assertEqual(out["registration_state"], "unrequested")
        event, = out["clips"]["road"]["examples"]
        self.assertFalse(event["before"]["resident"])
        self.assertTrue(event["after"]["resident"])
        self.assertEqual(event["asset"]["part"], 2)
        self.assertEqual(event["after"]["geometry"], 1)

    def test_same_address_cannot_hide_rebuild_refit_or_missing_owner(self):
        self.tracked_pair()
        for change in ("build_serial", "geometry_updates", "absent", "unknown"):
            doc = deepcopy(self.doc)
            for row in doc["frames"][1:]:
                w = rays(row)["witness"]
                if change == "absent":
                    w.pop("ray_owner")
                elif change == "unknown":
                    w["ray_owner"] = None
                else:
                    w["ray_owner"][change] += 1
            save(self.on / "road.json", doc)
            result = check.verify(self.on, self.off)
            with self.subTest(change=change):
                self.assertEqual(result["registration_state"], "observed")
                self.assertEqual(result["ray_state"], "incomplete")
                self.assertFalse(result["paired_ray_transition"])
                self.assertEqual(result["state"], "incomplete")

    def test_sample_needs_one_submitted_owner_for_the_same_group_and_part(self):
        self.tracked_pair()
        for change in (dict(active_models=2), dict(active_models=0), dict(active_boxes=1),
                       dict(mask=0), dict(mask=256), dict(group=3), dict(build_serial=0),
                       dict(geometry_updates=False), dict(triangles=10), dict(material=17),
                       dict(first_index=1005), dict(index_count=3)):
            doc = deepcopy(self.doc)
            rays(doc["frames"][1])["witness"]["ray_owner"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(doc, self.control, ["house"])

    def test_camera_and_ray_contradictions(self):
        edits = [
            lambda c: c["nanite_pages"]["runtime"]["feedback"].update(source_serial=3),
            lambda c: c["roster"]["active"][0].update(first_serial=98),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(resolved_material=18),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(material_matches=False),
            lambda c: c["nanite_pages"]["coverage"]["active"][0].update(owner=22),
            lambda c: c["visible_samples"][0].update(object=23),
            lambda c: c["roster"]["active"][0]["model_cook"]["asset"].update(index_count=3),
            lambda c: c["nanite_pages"].update(applied=False),
            lambda c: c["visible_samples"][0].update(error_px=16),
            lambda c: c["roster"]["ray_models"].update(published=9),
            lambda c: c["bank_sources"].append({}),
        ]
        for edit in edits:
            doc = deepcopy(self.doc)
            edit(doc["frames"][1]["cluster_geometry"])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check.compare(doc, self.control)
        for change in (dict(publication=1), dict(publication=5), dict(tlas_slot=1),
                       dict(geometry=0), dict(base=19), dict(camera_parent_offered=False)):
            doc = deepcopy(self.doc)
            rays(doc["frames"][1])["witness"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.compare(doc, self.control)

    def test_missing_samples_are_incomplete_even_with_post_upload_residency(self):
        for choice in ("no_missing_page", "missing_witness", "missing_control", "table_changed"):
            doc, control = deepcopy(self.doc), deepcopy(self.control)
            row = doc["frames"][0]
            if choice == "no_missing_page":
                c = row["cluster_geometry"]
                c["visible_samples"][0]["level"] = "fine"
                c.update(fine=1, fallback=0)
            elif choice == "missing_witness":
                row["lumen_evidence"]["surface_cache"]["counters"].pop("nanite_models")
            elif choice == "missing_control":
                control["frames"][0]["lumen_evidence"]["surface_cache"]["counters"].pop("nanite_models")
            else:
                rays(row)["witness"]["custom"] += 1
            with self.subTest(choice=choice):
                self.assertFalse(check.compare(doc, control)["examples"])

    def test_reassignment_needs_a_new_current_table_and_cannot_bridge_pages(self):
        frames = self.doc["frames"]
        source = deepcopy(frames[0]["cluster_geometry"]["bank_sources"][0])
        for row in frames[1:]:
            c = row["cluster_geometry"]
            for report in (c["roster"], c["nanite_pages"]["coverage"]):
                report["active"][0]["first_serial"] = 79
        with self.assertRaisesRegex(ValueError, "missing bank source"):
            check.compare(self.doc, self.control)
        source["first_serial"] = 79
        frames[1]["cluster_geometry"]["bank_sources"] = [source]
        self.assertFalse(check.compare(self.doc, self.control)["examples"])

    def test_disabled_camera_cannot_keep_a_model_even_if_no_hit_is_counted(self):
        self.control["frames"][1]["cluster_geometry"] = self.doc["frames"][1]["cluster_geometry"]
        with self.assertRaisesRegex(ValueError, "disabled control"):
            check.compare(self.doc, self.control)

    def test_reject_foreign_controls(self):
        for change in ("camera", "revision", "ray", "log"):
            control = deepcopy(self.control)
            if change == "camera":
                control["frames"][1]["eye"][2] += 1
            elif change == "revision":
                control["build"]["checkout_commit"] = "b" * 40
            elif change == "ray":
                rays(control["frames"][1]).update(rays(self.doc["frames"][1]))
            else:
                (self.off / "result.log").write_text("Uncaptured error\n")
            save(self.off / "road.json", control)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.verify(self.on, self.off)


if __name__ == "__main__":
    unittest.main()

"""Mixed native cascade and virtual captures for the installed sun mask comparison."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.earth_perf import mask_depth as check
from tools.tests import test_virtual_depth as vsm


PANE = dict(object="screen/perforated-metal/asset/12-3-45", row=10, glass=3, unavailable=None,
            selected=True, center=[1.5, 1.5, .5], normal=[0, 0, 1], size=[2., 2.])
VP = [[.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, 1, 0], [-.75, -.75, 0, 1]]
REQUEST = dict(vsm.REQUEST, kind="sun")


def payload(root, layer, values):
    file = f'layer-0006-{layer["kind"]}-0-depth.bin'
    data = struct.pack("<" + str(len(values)) + "H", *values)
    (root / "cross" / file).write_bytes(data)
    layer["depth"] = dict(file=file, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def log(root, pane):
    (root / "result.log").write_text(check.screen.PANE_LOG + json.dumps(pane) + "\n")


def fixture(root, mask):
    doc = vsm.fixture(root, True)
    vsm.schedule(root, [REQUEST, vsm.REQUEST])
    log(root, PANE)
    path = root / "inputs.json"
    meta = json.loads(path.read_bytes())
    arg = "--sun-cutout-shadows" if mask else "--no-sun-cutout-shadows"
    extra = ["--uv0-maps", "--physical-materials", "--no-shadow-slope-bias", "--no-z-stabilize",
             arg, "--settings-layer"]
    meta["args"].extend(extra + ["pane.json"])
    pane = dict(schema="eo-scoped-settings/1", at={"object/"+PANE["object"]: {"window/screen.install": True}})
    source = "capture/settings-layer.json"
    vsm.save(root / source, pane)
    meta["layer"] = dict(path=source, sha256=hashlib.sha256((root / source).read_bytes()).hexdigest())
    vsm.save(path, meta)
    doc["command_line"][-2:-2] = extra + [str(root / source)]
    for row in doc["frames"]:
        table = row["virtual_shadow_maps"]["c0_table"]
        table["view_proj_columns"] = VP
        table["cell_slots"][0][0], table["cell_slots"][4][0] = 36, 4
        row["sun_cutout_shadows"] = dict(requested=mask, active=mask, restart=True, slope_bias=False,
                                        fallback=None if mask else "disabled", source="kit albedo alpha", layers=int(mask))
    pages = vsm.layer(doc)
    pages["view_projection_columns"] = VP
    table = vsm.frame(doc)["virtual_shadow_maps"]["c0_table"]
    pages["vsm"]["table"] = table
    pages["vsm"]["caster_feedback"]["source_classes"]["slot_cells"] = [c for c, _ in table["cell_slots"]]
    ordinary = dict(pages, kind="sun", request=REQUEST)
    del ordinary["vsm"]
    width = vsm.WIDTH
    # C0 square [10,30) in each dimension. One extraneous change inside
    # belongs to a closer wall. An unrelated edge is outside the pane.
    cascade = [32768]*(width*width)
    cascade[12*width+11] = 65535 if mask else 32768
    cascade[23*width+24] = 40666 if mask else 32768
    cascade[25*width+12] = 65535 if mask else 700
    cascade[0] = 65535 if mask else 32768
    payload(root, ordinary, cascade)
    # Static slot 0 contains one projected center at interior (0, 1).
    # The guard and posed half deliberately contain opposite changes.
    atlas = [65535]*(width*width)
    atlas[5*width+4] = 65535 if mask else 32768
    atlas[5*width+3] = atlas[25*width+4] = 32768 if mask else 65535
    payload(root, pages, atlas)
    vsm.frame(doc)["secondary_layers"] = [pages, ordinary]
    vsm.save(root / "cross.json", doc)
    return doc


class MaskDepth(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on, self.off = [Path(tmp.name) / name for name in ("on", "off")]
        self.doc = fixture(self.on, True)
        self.control = fixture(self.off, False)

    def verify(self):
        return check.verify(self.on, self.off)

    def test_locked_pane_requires_matching_stable_pack_contents(self):
        vsm.locked(self.on)
        control = vsm.locked(self.off)
        report = self.verify()
        self.assertEqual(report["state"], "observed")
        self.assertEqual(report["capture_locks"]["cross"]["pack_digest"], "1234567890abcdef")
        for change, error in (
                (lambda d: d["settle_at_start"]["lock"].update(pack_digest="1234567890abcdee"),
                 "different capture lock packs"),
                (lambda d: d["settle_at_start"]["lock"].update(locked=False), "capture lock did not hold"),
                (lambda d: vsm.frame(d).update(uploads_pending=1), "lost streaming stability")):
            doc = deepcopy(control)
            change(doc)
            vsm.save(self.off / "cross.json", doc)
            with self.assertRaisesRegex(ValueError, error):
                self.verify()

    def test_mask_depth_compares_submitted_poses_before_crediting_openings(self):
        vsm.locked_with_poses(self.on)
        control = vsm.locked_with_poses(self.off)
        report = self.verify()
        self.assertEqual(report["capture_locks"]["cross"]["agent_poses"]["matched_draws"], 3)
        for change in (lambda row: row.pop("agent_pose"),
                       lambda row: row["agent_pose"].update(sha256="d" * 64),
                       lambda row: row["agent_pose"].update(feed_current=False)):
            doc = deepcopy(control)
            change(vsm.frame(doc))
            vsm.save(self.off / "cross.json", doc)
            with self.assertRaisesRegex(ValueError, "agent pose"):
                self.verify()

    def test_exact_projected_depth_ignores_closer_casters_guard_and_posed_layers(self):
        report = self.verify()
        self.assertEqual(report["state"], "observed", report["gaps"])
        sun, pages = [report["totals"][k] for k in ("sun", "virtual_sun")]
        self.assertEqual([sun[k] for k in ("projected", "on_plane", "off_plane_changed",
                                          "opened_clear", "revealed_farther")], [400, 399, 1, 1, 1])
        self.assertEqual([pages[k] for k in ("projected", "on_plane", "opened_clear", "nearer")], [1, 1, 1, 0])

    def test_raster_control_ownership_and_near_depth_do_not_prove_openings(self):
        for key, value in (("active", False), ("requested", False), ("layers", 0), ("source", "other"),
                           ("fallback", "disabled"), ("restart", False), ("slope_bias", True)):
            doc = deepcopy(self.doc)
            vsm.frame(doc)["sun_cutout_shadows"][key] = value
            vsm.save(self.on / "cross.json", doc)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
        doc = deepcopy(self.doc)
        pages = vsm.layer(doc)
        atlas = [65535]*vsm.WIDTH**2
        atlas[5*vsm.WIDTH+4] = 1
        payload(self.on, pages, atlas)
        vsm.save(self.on / "cross.json", doc)
        report = self.verify()
        self.assertEqual(report["state"], "partial")
        self.assertEqual(report["totals"]["virtual_sun"]["nearer"], 1)
        self.assertFalse(report["totals"]["virtual_sun"]["opened_clear"])

    def test_disabled_and_unsupported_routes(self):
        control = deepcopy(self.control)
        vsm.frame(control)["sun_cutout_shadows"]["layers"] = 1
        vsm.save(self.off / "cross.json", control)
        with self.assertRaises(ValueError):
            self.verify()
        vsm.save(self.off / "cross.json", self.control)
        vsm.frame(self.doc)["sun_cutout_shadows"].update(active=False, layers=0, fallback="pipeline unavailable")
        vsm.save(self.on / "cross.json", self.doc)
        report = self.verify()
        self.assertEqual(report["state"], "partial")
        self.assertEqual(report["totals"]["sun"]["projected"], 0)

    def test_pane_installation_and_layer_digest(self):
        for key, value in (("object", "different"), ("selected", False), ("row", 11), ("glass", 5),
                           ("size", [3., 2.]), ("normal", [0, 1, 0]), ("center", [1., 1., .5])):
            log(self.on, dict(PANE, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
        log(self.on, PANE)
        (self.on / "capture/settings-layer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "settings layer digest"):
            self.verify()

    def test_release_projection_clock_and_bytes(self):
        for key in ("build", "defaults", "pose", "projection", "serial", "frame", "hash", "epoch"):
            doc = deepcopy(self.doc)
            frame = vsm.frame(doc)
            sun = frame["secondary_layers"][1]
            if key == "build":
                doc["build"]["exe_sha256"] = "e"*64
            elif key == "defaults":
                doc["command_line"].insert(1, "--extra")
            elif key == "pose":
                frame["eye"][0] += .1
            elif key == "projection":
                sun["view_projection_columns"] = vsm.VP
            elif key in ("serial", "frame"):
                sun[key] += 1
            elif key == "epoch":
                vsm.layer(doc)["vsm"]["table"]["source_epoch"] += 1
            else:
                sun["depth"]["sha256"] = "f"*64
            vsm.save(self.on / "cross.json", doc)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()

    def test_virtual_overflow_and_terrain_only_draw_cannot_claim_a_model(self):
        for overflow in (True, False):
            doc = deepcopy(self.doc)
            vsm_proof = vsm.layer(doc)["vsm"]
            pages = deepcopy(vsm.frame(doc)["virtual_shadow_maps"])
            vsm.receipt(pages, True, over=overflow)
            same = pages["caster_feedback"]
            same["serial"] = pages["c0_table"]["serial"]
            same["source_classes"]["static_redraw_mask"] = 255
            if not overflow:
                same["source_classes"]["static"]["single_range"].update(candidates=0, accepted=0)
            vsm_proof.update(overflow_mask=int(overflow), caster_feedback=same)
            vsm.save(self.on / "cross.json", doc)
            with self.subTest(overflow=overflow):
                report = self.verify()
                self.assertEqual(report["state"], "partial")
                self.assertFalse(report["totals"]["virtual_sun"]["opened_clear"])

    def test_incomplete_window_is_partial_and_unaccounted_window_is_invalid(self):
        vsm.frame(self.doc)["secondary_layers"].pop()
        vsm.save(self.on / "cross.json", self.doc)
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.verify()
        self.doc["missing_secondary_layers"] = [REQUEST]
        vsm.save(self.on / "cross.json", self.doc)
        report = self.verify()
        self.assertEqual(report["state"], "partial")
        self.assertFalse(report["totals"]["sun"]["projected"])
        self.assertEqual(report["totals"]["virtual_sun"]["opened_clear"], 1)

    def test_depth_changes_across_an_oblique_pane(self):
        pane = dict(PANE, center=[0, 0, .5], normal=[.6, 0, .8], size=[1, 1])
        points = {(x, y): z for x, y, z in check.footprint(pane, vsm.VP, 10, 10)}
        self.assertAlmostEqual(points[(3, 4)], .725*65535)
        self.assertAlmostEqual(points[(6, 4)], .275*65535)
        self.assertNotIn((2, 4), points)

    def test_grazing_and_subtexel_without_a_sampled_center(self):
        for pane in (dict(PANE, normal=[1, 0, 0]), dict(PANE, size=[.01, .01])):
            with self.subTest(pane=pane):
                self.assertEqual(list(check.footprint(pane, VP, 40, 40)), [])

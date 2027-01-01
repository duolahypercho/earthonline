"""The private city drive must reach a real sign and retain its registered parts."""
import base64
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import breakaway_proof as drive
from earth_perf import release

BASE = ["--play", "--no-smooth-time", "--fillmore-geary-detail"]
X, Z = drive.AIM


def plate(enabled=True):
    post = dict(source=7, part=12, slot=112, home=[X, 2, Z], model=4,
                plate_model=5, plate_variant=42)
    return dict(tile=[-10, -6], part=13, slot=113, at=[X, 4.3, Z + 0.03],
                detached=False, post=post if enabled else None)


def ownership(enabled, hit):
    sign = plate(enabled)
    rows = []
    if hit:
        sign["detached"] = True
        for model, variant, part in ((4, 0, 12), (5, 42, 13)):
            rows.append(dict(body=94, tile=sign["tile"], source=7, part=part, slot=100 + part,
                             model=model, variant=variant, body_position=[X+1, 2, Z],
                             trace="tilted_excluded"))
    return dict(signs=[sign], enabled=enabled, bodies=int(hit), unbound_bodies=0,
                resident_bodies=int(hit), resident_parts=len(rows), sample=rows)


class PrivatePlay:
    """Only emulate input transport and presentations. No engine process."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.commands = []
        self.frame = self.driven = 0
        self.activated = self.boarded = False

    def request(self, live, actor, name, data, **kwargs):
        self.frame += 1
        self.commands.append((name, data))
        result = dict(revision="host-3", presented_revision="host-3", presented_frame=self.frame)
        if name == "earth_activate":
            self.activated = True
        elif name == "earth_play":
            if data["input"].get("vehicle"):
                self.boarded = True
            if data["input"].get("forward"):
                self.driven += 1
        elif name in ("earth_status", "earth_frame"):
            here = [drive.START[0], 2, drive.START[1]] if not self.driven else [X-2, 2, Z]
            driver = dict(car="vehicle.sedan", throttle=float(self.driven > 0))
            player = dict(mode="Driving(1)" if self.boarded else "OnFoot", feet=here,
                          activated=int(self.activated), driving=driver if self.boarded else None)
            props = dict(enabled=True, gpu_enabled=True,
                         breakaway=ownership(self.enabled, self.enabled and bool(self.driven)))
            stream = dict(props=props, presented_frame=self.frame)
            result.update(offscreen=True, editable=True, values={"paused": False}, player=player,
                          viewport=[1920, 1080], camera={}, rendering={"city_stream": stream})
            if name == "earth_frame":
                result["image"] = {"data": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()}
        return result


class TestBreakawayProof(unittest.TestCase):
    def report(self, enabled):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        release.save_json(root / "inputs.json", dict(
            editor_check=True, breakaway_check=True, commits={"game": "abc"},
            args=BASE + [drive.ON if enabled else drive.OFF]))
        (root / "result.log").write_text("Earth live READY\n")
        host = PrivatePlay(enabled)
        with patch.object(drive.game, "request", side_effect=host.request):
            drive.inspect(root, root)
        start = next(i for i, c in enumerate(host.commands) if c[0] == "earth_activate")
        self.assertNotIn("earth_apply", [op for op, _ in host.commands[start:]])
        taps = [data["input"] for op, data in host.commands if op == "earth_play"]
        self.assertTrue(taps[0]["vehicle"])
        self.assertEqual(taps[1]["forward"], 1)
        self.assertTrue(taps[-1]["handbrake"])
        return root

    def test_piece_commands_bind_to_the_driven_post_and_published_pool(self):
        witness = dict(instance=112, model=4, mesh=34, packed_pose=239, source_first=18, source_count=12,
                       page_first=4096, draw_count=9, instances=3, loose=1)
        view = dict(resident_commands=1, trimmed_commands=1, witness=witness)
        report = dict(bound_parts=2, pool=dict(generation=1, resident=1, capacity=2, installed_after=2),
                      sample=dict(serial=4, age=1, generation=1, camera=view, sun=copy.deepcopy(view)))
        row = dict(frame=30, loose=ownership(True, True), pages=report)
        pair = drive.page_draws([row, dict(row, frame=31)], plate(), True)
        self.assertEqual(pair["state"], "matched")
        self.assertEqual([v["body"] for v in pair["draws"]["sun"]], [94])
        for field, bad in (("instance", 315), ("model", 5)):
            changed = copy.deepcopy(row)
            changed["pages"]["sample"]["camera"]["witness"][field] = bad
            self.assertEqual(drive.page_draws([changed], plate(), True)["state"], "partial")
        report["pool"]["generation"] = 2
        self.assertEqual(drive.page_draws([row], plate(), True)["state"], "partial")
        report["pool"]["generation"] = 1
        with self.assertRaisesRegex(ValueError, "Stale page"):
            drive.page_draws([row], plate(False), False)
        for field, bad in (("page_first", 21), ("draw_count", 2), ("loose", 0)):
            changed = copy.deepcopy(row)
            changed["pages"]["sample"]["sun"]["witness"][field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Invalid detached index"):
                drive.page_draws([changed], plate(), True)
        report["pool"]["installed_after"] = 4
        with self.assertRaisesRegex(ValueError, "Unpublished"):
            drive.page_draws([row], plate(), True)

    def test_private_request_needs_explicit_physics_and_both_sides_use_the_same_plate(self):
        self.assertTrue(drive.plan(BASE+[drive.ON], True, False))
        self.assertFalse(drive.plan(BASE+[drive.OFF], True, False))
        for args in ([], [drive.ON, drive.OFF], [drive.ON, "--no-prop-colliders"],
                     [drive.ON, "--clip"], [drive.OFF, "--replay-physics"]):
            with self.assertRaises(ValueError):
                drive.plan(BASE+args, True, False)
        for editor, atlas in ((False, False), (True, True)):
            with self.assertRaises(ValueError):
                drive.plan(BASE+[drive.ON], editor, atlas)
        a, b = plate(), plate(False)
        other = {**a, "at": [X+1, 4.3, Z]}
        self.assertEqual(drive.identity(drive.target([other, a])), drive.identity(drive.target([b, other])))
        self.assertIsNone(drive.target([]))

    def test_inactive_negative_control_and_registered_moving_body(self):
        on = self.report(True)
        off = self.report(False)
        pair = drive.compare(on, off)
        self.assertEqual(pair["active"]["body"]["body"], 94)
        self.assertEqual(pair["inactive"]["final"], [])
        with self.assertRaises(ValueError):
            drive.compare(on, on)
        with (on / "result.log").open("a") as f:
            f.write("gpu: uncaptured error: validation failed\n")
        with self.assertRaisesRegex(ValueError, "Renderer failed"):
            drive.compare(on, off)

    def test_reject_partial_or_unrelated_drives(self):
        on, off = self.report(True), self.report(False)
        steps = release.load_json(on / "drive.json", [])
        for change in (
            lambda r: r[1].update(frame=r[0]["frame"]),
            lambda r: r[1].update(throttle=0),
            lambda r: r[1].update(vehicle="vehicle.delivery_van"),
            lambda r: r[1].update(car=r[0]["car"]),
            lambda r: r[-1]["loose"]["sample"][1].update(slot=112),
            lambda r: r[-1]["loose"]["sample"][1].update(variant=33),
            lambda r: r[-1]["loose"]["sample"][0].update(body=200),
            lambda r: r[-1]["loose"]["sample"][1].update(source=9),
            lambda r: r[-1]["loose"]["sample"].pop(),
            lambda r: r[-1]["loose"]["signs"][0].update(detached=False),
        ):
            data = copy.deepcopy(steps)
            change(data)
            with self.assertRaises(ValueError):
                drive.check(data, True)
        inactive = release.load_json(off / "drive.json", [])
        inactive[-1]["loose"] = ownership(False, True)
        with self.assertRaises(ValueError):
            drive.check(inactive, False)

    def test_invalid_or_stale_prop_evidence_is_never_off(self):
        data = PrivatePlay(False).request(None, "p", "earth_status", {})
        self.assertFalse(drive.sample(data, False)["enabled"])
        stream = data["rendering"]["city_stream"]
        stream["presented_frame"] += 1
        with self.assertRaises(ValueError):
            drive.sample(data, False)
        stream["presented_frame"] -= 1
        stream["props"].pop("breakaway")
        with self.assertRaises(ValueError):
            drive.sample(data, False)

    def test_pair_refuses_mismatched_anchor_arguments_or_stale_images(self):
        on, off = self.report(True), self.report(False)
        inputs = release.load_json(off / "inputs.json", {})
        release.save_json(off / "inputs.json", {**inputs, "commits": {"game": "def"}})
        with self.assertRaisesRegex(ValueError, "commits"):
            drive.compare(on, off)
        release.save_json(off / "inputs.json", inputs)
        for name in ("00-standing", "01-after"):
            p = off / (name + ".json")
            data = release.load_json(p, {})
            data["rendering"]["city_stream"]["props"]["breakaway"]["signs"][0]["at"][0] += 0.25
            release.save_json(p, data)
        steps = release.load_json(off / "drive.json", [])
        for row in steps:
            row["loose"]["signs"][0]["at"][0] += 0.25
        release.save_json(off / "drive.json", steps)
        with self.assertRaisesRegex(ValueError, "physical plate"):
            drive.compare(on, off)

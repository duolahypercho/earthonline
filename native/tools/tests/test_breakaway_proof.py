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


def plate(enabled=True, aim=drive.AIM):
    x, z = aim
    post = dict(source=7, part=12, slot=112, home=[x, 2, z], model=4,
                plate_model=5, plate_variant=42)
    return dict(tile=[int(x // 128), int(z // 128)], part=13, slot=113, at=[x, 4.3, z + 0.03],
                detached=False, post=post if enabled else None)


def ownership(enabled, hit, aim=drive.AIM):
    sign = plate(enabled, aim)
    x, z = aim
    rows = []
    if hit:
        sign["detached"] = True
        for model, variant, part in ((4, 0, 12), (5, 42, 13)):
            rows.append(dict(body=94, tile=sign["tile"], source=7, part=part, slot=100 + part,
                             model=model, variant=variant, body_position=[x+1, 2, z],
                             trace="tilted_excluded"))
    return dict(signs=[sign], enabled=enabled, bodies=int(hit), unbound_bodies=0,
                resident_bodies=int(hit), resident_parts=len(rows), sample=rows)


def feedback(serial):
    witness = dict(instance=112, model=4, mesh=34, packed_pose=0x800000ef, instance_tile=[0, 0], source_first=18,
                   source_count=12, page_first=4096, draw_count=9, instances=3, loose=1)
    view = dict(resident_commands=1, trimmed_commands=1, witness=witness)
    return dict(bound_parts=2, pool=dict(generation=1, resident=1, capacity=2, installed_after=2),
                sample=dict(active=True, serial=serial, age=1, generation=1, camera=view, sun=copy.deepcopy(view)))


class PrivatePlay:
    """Only emulate input transport and presentations. No engine process."""
    def __init__(self, enabled, alternate=False):
        self.alternate = alternate
        self.start, self.aim = ((-26.5, 12.), (-0.5, 12.)) if alternate else (drive.START, drive.AIM)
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
            x, z = self.aim
            here = [self.start[0], 2, self.start[1]] if not self.driven else [x-2, 2, z]
            driver = dict(car="vehicle.sedan", throttle=float(self.driven > 0))
            player = dict(mode="Driving(1)" if self.boarded else "OnFoot", feet=here,
                          activated=int(self.activated), driving=driver if self.boarded else None)
            props = dict(enabled=True, gpu_enabled=True,
                         breakaway=ownership(self.enabled, self.enabled and bool(self.driven), self.aim))
            if self.alternate and self.enabled and self.driven:
                props["breakaway_pages"] = feedback(self.frame)
            elif self.alternate and not self.enabled:
                props["breakaway_pages"] = {"fallback": "breakaway props disabled", "sample": None}
            stream = dict(props=props, presented_frame=self.frame)
            result.update(offscreen=True, editable=True, values={"paused": False}, player=player,
                          viewport=[1920, 1080], camera={"eye_m": [here[0]-4, here[1]+1, here[2]]},
                          rendering={"city_stream": stream})
            if name == "earth_frame":
                result["image"] = {"data": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()}
        return result


class TestBreakawayProof(unittest.TestCase):
    def report(self, enabled, alternate=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        release.save_json(root / "inputs.json", dict(
            editor_check=True, breakaway_check=True, commits={"game": "abc"},
            args=BASE + [drive.ON if enabled else drive.OFF]
            + (["--spawn", "-26.5,12,1.5707963267948966"] if alternate else [])))
        (root / "result.log").write_text("Earth live READY\n")
        host = PrivatePlay(enabled, alternate)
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
        report = feedback(4)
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

    def test_portable_course_crosses_with_registered_pose_and_control(self):
        self.assertEqual(drive.route(["--spawn", "-1248,-728,0"]), (drive.START, drive.AIM))
        for malformed in ("0,0,inf", "0", "-1,2,3,4"):
            with self.assertRaises(ValueError):
                drive.route(["--spawn", malformed])
        on, off = self.report(True, True), self.report(False, True)
        pair = drive.compare(on, off, strict_pages=True, require_crossing=True)
        hit = pair["active"]["crossing"]
        self.assertEqual((hit["source"], hit["to"], hit["body"], hit["slot"]), ([-1, 0], [0, 0], 94, 112))
        self.assertIsNone(pair["inactive"]["crossing"])
        for arm in ("active", "inactive"):
            self.assertEqual(pair[arm]["camera_travel"]["eye_along_drive_m"], 24.)
        serial = hit["pages"]["paired_serial"]
        paired = next(p for p in pair["active"]["index_pages"]["paired"] if p["serial"] == serial)
        self.assertEqual(paired["camera_tile"], hit["to"])
        self.assertEqual(paired["sun_tile"], hit["to"])
        pages = pair["active"]["index_pages"]["paired"]
        self.assertTrue(pages and all(page["body"] == hit["body"] for page in pages))
        with self.assertRaisesRegex(ValueError, "disabled page control"):
            steps = release.load_json(off / "drive.json", [])
            steps[1]["pages"] = None
            release.save_json(off / "drive.json", steps)
            drive.compare(on, off, strict_pages=True)

    def test_crossing_rejects_fresh_commands_for_the_old_or_missing_gpu_origin(self):
        on, off = self.report(True, True), self.report(False, True)
        original = release.load_json(on / "drive.json", [])
        for views, tile in ((("camera", "sun"), [-1, 0]), (("sun",), [-1, 0]),
                            (("camera",), [0, -1]), (("sun",), [False, 0]),
                            (("camera",), None), (("camera", "sun"), "missing")):
            rows = copy.deepcopy(original)
            for row in rows[1:]:
                for view in views:
                    witness = row["pages"]["sample"][view]["witness"]
                    if tile == "missing":
                        del witness["instance_tile"]
                    else:
                        witness["instance_tile"] = tile
            release.save_json(on / "drive.json", rows)
            with self.subTest(views=views, tile=tile), self.assertRaisesRegex(ValueError, "GPU post origins"):
                drive.compare(on, off, strict_pages=True, require_crossing=True)

    def test_crossing_camera_must_follow_both_drives_before_braking(self):
        on, off = self.report(True, True), self.report(False, True)
        for root in (on, off):
            path = root / "drive.json"
            original = release.load_json(path, [])
            for defect in ("missing", "fixed", "sideways", "reverse", "jitter", "brake_only"):
                rows = copy.deepcopy(original)
                start = rows[0]["eye_m"]
                for row in rows[1:]:
                    if defect == "missing":
                        del row["eye_m"]
                    elif defect == "brake_only" and row["phase"] == "brake":
                        # Even a closer approach under braking cannot stand in for the driving camera.
                        row["car"][0] += 1
                    else:
                        step = {"reverse": -24., "jitter": 0.05}.get(defect, 0.)
                        row["eye_m"] = [start[0]+step, start[1], start[2]+(24 if defect == "sideways" else 0)]
                release.save_json(path, rows)
                with self.subTest(on=root == on, defect=defect), self.assertRaisesRegex(ValueError, "[Cc]amera"):
                    drive.compare(on, off, strict_pages=True, require_crossing=True)
            release.save_json(path, original)

    def test_require_crossing_rejects_player_only_and_a_returning_piece(self):
        on, off = self.report(True), self.report(False)
        with self.assertRaisesRegex(ValueError, "paired camera"):
            drive.compare(on, off, strict_pages=True)
        steps = release.load_json(on / "drive.json", [])
        steps[-1]["car"][0] = -1151.
        release.save_json(on / "drive.json", steps)
        with self.assertRaisesRegex(ValueError, "street tile"):
            drive.compare(on, off, require_crossing=True)
        on, off = self.report(True, True), self.report(False, True)
        image = release.load_json(on / "01-after.json", {})
        for row in image["rendering"]["city_stream"]["props"]["breakaway"]["sample"]:
            row["body_position"][0] = -0.1
        release.save_json(on / "01-after.json", image)
        with self.assertRaisesRegex(ValueError, "street tile"):
            drive.compare(on, off, require_crossing=True)

    def test_crossing_needs_new_feedback_after_body_reaches_the_adjacent_tile(self):
        on, off = self.report(True, True), self.report(False, True)
        steps = release.load_json(on / "drive.json", [])
        for row in steps[1:-1]:
            for part in row["loose"]["sample"]:
                part["body_position"][0] = -0.25
        # The last presentation only repeats the previous serial.
        steps[-1]["pages"] = steps[-2]["pages"]
        release.save_json(on / "drive.json", steps)
        self.assertTrue(drive.compare(on, off, require_crossing=True)["active"]["crossing"])
        with self.assertRaisesRegex(ValueError, "No new paired feedback"):
            drive.compare(on, off, strict_pages=True, require_crossing=True)

    def test_crossing_rejects_old_draw_first_reported_on_the_new_tile(self):
        on, off = self.report(True, True), self.report(False, True)
        steps = release.load_json(on / "drive.json", [])
        for row in steps[1:3]:
            for part in row["loose"]["sample"]:
                part["body_position"][0] = -0.25
        crossing = steps[3]["frame"]
        for row in steps[1:]:
            # The page clock starts six presentations later. The last pair
            # arrives at the crossing but belongs to the previous tile.
            now = row["frame"] - 6
            draw = min(row["frame"], crossing) - 8
            row["pages"] = feedback(draw)
            row["pages"]["sample"]["age"] = now - draw
        release.save_json(on / "drive.json", steps)
        self.assertTrue(drive.compare(on, off, strict_pages=True)["active"]["index_pages"]["paired"])
        with self.assertRaisesRegex(ValueError, "No new paired feedback drawn"):
            drive.compare(on, off, strict_pages=True, require_crossing=True)

        # The very first draw on the new tile is eligible even if read late.
        for row in steps[4:]:
            row["pages"]["sample"].update(serial=crossing - 6, age=row["frame"] - crossing)
        release.save_json(on / "drive.json", steps)
        moved = drive.compare(on, off, strict_pages=True, require_crossing=True)["active"]["crossing"]
        self.assertEqual(moved["pages"], dict(first_observed_clock=crossing - 6,
                                              paired_serial=crossing - 6, reported_at=steps[4]["frame"]))

    def test_crossing_waits_for_observed_page_clock_across_skipped_samples(self):
        on, off = self.report(True, True), self.report(False, True)
        steps = release.load_json(on / "drive.json", [])
        steps[1]["pages"] = None
        steps[2]["pages"]["sample"] = None
        first = steps[3]["frame"]
        # Repeated old reads and absent samples cannot establish a matched draw.
        for row in steps[3:]:
            row["pages"]["sample"].update(serial=first - 1, age=row["frame"] - first + 1)
        steps[4]["pages"] = None
        release.save_json(on / "drive.json", steps)
        with self.assertRaisesRegex(ValueError, "No new paired feedback drawn"):
            drive.compare(on, off, strict_pages=True, require_crossing=True)

        # A later observation may skip serials and still report a current pair.
        for row in steps[5:]:
            row["pages"]["sample"].update(serial=first + 2, age=row["frame"] - first - 2)
        release.save_json(on / "drive.json", steps)
        active = drive.compare(on, off, strict_pages=True, require_crossing=True)["active"]
        self.assertEqual(active["crossing"]["pages"]["paired_serial"], first + 2)

    def test_crossing_refuses_discontinuous_clocks_even_with_newer_draws(self):
        on, off = self.report(True, True), self.report(False, True)
        steps = release.load_json(on / "drive.json", [])
        for shift in (-1, 1, 30):
            rows = copy.deepcopy(steps)
            for row in rows[1:]:
                row["pages"]["sample"]["age"] = 3
            rows[4]["pages"] = None
            for row in rows[5:]:
                row["pages"]["sample"]["age"] += shift
            release.save_json(on / "drive.json", rows)
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "detached page clock discontinuity"):
                drive.compare(on, off, strict_pages=True, require_crossing=True)

    def test_strict_pages_rejects_independent_serials_invalid_flags_and_unrelated_poses(self):
        on, off = self.report(True, True), self.report(False, True)
        steps = release.load_json(on / "drive.json", [])
        for defect in ("serial", "flag", "pose", "active", "slot", "roster", "fallback"):
            rows = copy.deepcopy(steps)
            for i, row in enumerate(rows[1:]):
                sample = row["pages"]["sample"]
                if defect == "serial":
                    sample["camera" if i % 2 else "sun"].update(resident_commands=0, trimmed_commands=0, witness=None)
                elif defect == "flag":
                    for view in ("sun", "camera"):
                        sample[view]["witness"]["packed_pose"] = 239
                elif defect == "pose":
                    sample["sun"]["witness"]["packed_pose"] += 1
                elif defect == "slot":
                    sample["camera"]["witness"]["instance"] += 1
                elif defect == "roster":
                    row["pages"]["bound_parts"] += 1
                elif defect == "fallback":
                    row["pages"]["fallback"] = "prop views suppressed"
                else:
                    sample["active"] = False
            release.save_json(on / "drive.json", rows)
            with self.subTest(defect=defect), self.assertRaisesRegex(ValueError, "paired camera"):
                drive.compare(on, off, strict_pages=True)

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

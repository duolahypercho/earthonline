# SPDX-License-Identifier: Apache-2.0
"""Offline regression for studio_body. Run python -B studio_body_checks.py
with the studio source directory on PYTHONPATH. No saved actors are used.
"""
import hashlib
import math
import struct
import unittest

import studio_body


# Independent native order so a changed landmark index cannot silently pass.
NAMES = "Hips Spine Spine1 Spine2 Neck Head Jaw LeftEye RightEye".split()
for side in ("Left", "Right"):
    NAMES.extend(side + part for part in ("Shoulder", "Arm", "ForeArm", "Hand"))
    NAMES.extend(f"{side}Hand{digit}{n}" for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky")
                 for n in (1, 2, 3))
NAMES.extend(side + part for side in ("Left", "Right") for part in ("UpLeg", "Leg", "Foot", "ToeBase"))


def pose(*, hip=(0, 0), shoulder=(0, 0), eyes=(0, 0), chest=(0, 0), stride=1, rise=0,
         heading=0, origin=(0., 0., 0.), tick=0):
    """Synthetic landmarks in metres. Each line has independent yaw and roll."""
    points = {"Hips": (.025, 1. + .010 * rise, .1),
              "Spine2": (-.015, 1.4 + .006 * rise, .2),
              "Head": (.010, 1.7 + .002 * rise, .15)}

    def add(p, delta):
        return tuple(a + b for a, b in zip(p, delta))

    def line(part, midpoint, radius, angles):
        yaw, roll = map(math.radians, angles)
        for name, r in (("Left", radius), ("Right", -radius)):
            points[name + part] = add(midpoint, (r*math.cos(yaw), r*math.tan(roll), -r*math.sin(yaw)))

    line("UpLeg", points["Hips"], .10, hip)
    line("Shoulder", points["Spine2"], .014, chest)
    line("Arm", points["Spine2"], .20, shoulder)
    line("Eye", add(points["Head"], (0., .02, .08)), .03, eyes)
    # 3-4-5 triangles, with different elbow and knee angles on each side.
    for name, sign in (("Left", 1), ("Right", -1)):
        arm = points[name + "Arm"]
        elbow = points[name + "ForeArm"] = add(arm, (0., -.24, sign*.18*stride))
        points[name + "Hand"] = add(elbow, (0., -.15, -.20*stride) if sign > 0 else (0., -.25, 0.))
        knee = points[name + "Leg"] = add(points[name + "UpLeg"], (0., -.4, -sign*.30*stride))
        points[name + "Foot"] = add(knee, (0., -.4, 0. if sign > 0 else -.30*stride))

    s, c = math.sin(math.radians(heading)), math.cos(math.radians(heading))

    def world(p):
        x, y, z = p
        return list(add(origin, (c*x+s*z, y, c*z-s*x)))

    joints = [dict(name=n, xyz=world(points.get(n, (0., 0., 0.)))) for n in NAMES]
    for i, parent in ((9, 3), (10, 9), (28, 3), (29, 28)):
        joints[i]["parent"] = parent
    digest = "ab" * 32
    raw = dict(tick=tick, heading_deg=heading, level_origin_m=list(origin), joints=joints,
               motion=dict(level=dict(route="left"), pose_rows_sha256=digest))
    return raw, dict(tick=tick, camera_status="verified", pose_hash=digest)


class BodyChecks(unittest.TestCase):
    def measured(self, **options):
        result = studio_body.read(*pose(**options))
        self.assertIsNotNone(result)
        self.assertTrue(all(math.isfinite(v) for v in result.values()))
        return result

    def check_values(self, actual, **expected):
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key], value, delta=1e-6, msg=key)

    def test_chest_line_independent_of_arm_and_heading(self):
        self.assertEqual([NAMES[i] for i in (9, 10, 28, 29)],
                         ["LeftShoulder", "LeftArm", "RightShoulder", "RightArm"])
        for yaw in (0, 90, -135):
            result = self.measured(chest=(-7, 4), shoulder=(10, -2), hip=(3, 2),
                                   eyes=(1, -5), heading=yaw, origin=(2, .5, -1))
            self.check_values(result, chest_yaw=-7, chest_roll=4, shoulder_yaw=10,
                              shoulder_roll=-2, hip_yaw=3, hip_roll=2, head_yaw=1, head_roll=-5)

    def test_bad_chest_preserves_three_verified_lines(self):
        for damage in (lambda j: j[9].update(name="LeftArm"),
                       lambda j: j[28].pop("parent"),
                       lambda j: j[10].update(parent=3),
                       lambda j: j[28].update(xyz=j[9]["xyz"]),
                       lambda j: j[9].update(xyz=[0, True, 0]),
                       lambda j: j[9].update(xyz=[0, math.nan, 0])):
            raw, frame = pose(chest=(4, 2), shoulder=(12, 3))
            damage(raw["joints"])
            result = studio_body.read(raw, frame)
            self.assertNotIn("chest_yaw", result)
            self.assertNotIn("chest_roll", result)
            self.check_values(result, hip_yaw=0, shoulder_yaw=12, head_yaw=0, chest_height_mm=1400)

    def test_keyed_stair_height_follows_camera(self):
        for sign in (-1, 1):
            keyed, legacy = [], []
            for tick, offset, shift in ((14, -.070, 0.), (15, .075, .150)):
                raw, frame = pose(tick=tick)
                raw["motion"].pop("level")
                raw.pop("level_origin_m")
                raw.update(studio_floor=False, stage_y_m=sign*offset)
                for joint in raw["joints"]:
                    joint["xyz"][1] -= sign*shift
                keyed.append(studio_body.read(raw, frame))
                raw.pop("stage_y_m")
                legacy.append(studio_body.read(raw, frame))
                self.check_values(legacy[-1], hip_height_mm=1000*(1-sign*shift))
                # A visible floor already includes the actual riser height.
                for joint in raw["joints"]:
                    joint["xyz"][1] += sign*shift
                raw.update(studio_floor=True, stage_y_m=0.)
                self.check_values(studio_body.read(raw, frame), hip_height_mm=1000, head_height_mm=1700)
            for key in ("hip_height_mm", "chest_height_mm", "head_height_mm"):
                self.assertAlmostEqual(keyed[1][key]-keyed[0][key], -5*sign)
                self.assertAlmostEqual(legacy[1][key]-legacy[0][key], -150*sign)
            self.check_values(keyed[1], hip_side_mm=25, chest_yaw=0, spine_lean=14.03624347)
        for bad in (math.inf, math.nan, True, None, "0"):
            raw, frame = pose()
            raw.update(studio_floor=False, stage_y_m=bad)
            self.assertIsNone(studio_body.read(raw, frame))

    def test_signed_degrees_and_millimetres(self):
        self.assertEqual(len(NAMES), 55)
        self.check_values(self.measured(), hip_side_mm=25, chest_side_mm=-15, head_side_mm=10,
                          hip_height_mm=1000, chest_height_mm=1400, head_height_mm=1700,
                          spine_lean=14.03624347, face_pitch=14.03624347,
                          left_arm=36.86989765, right_arm=-36.86989765,
                          left_thigh=-36.86989765, right_thigh=36.86989765,
                          left_elbow=90, right_elbow=36.86989765,
                          left_knee=36.86989765, right_knee=73.73979529,
                          left_shoulder_mm=100, right_shoulder_mm=100,
                          left_elbow_mm=280, right_elbow_mm=-80,
                          left_wrist_mm=80, right_wrist_mm=-80,
                          left_wrist_out_mm=160, right_wrist_out_mm=240,
                          left_ankle_mm=-300, right_ankle_mm=0)

    def test_screen_overlap_does_not_change_anatomical_spacing(self):
        for angle in (0., 8., 90., -135.):
            raw, frame = pose(heading=angle, origin=(2.5, 0.0, -1.9))
            for foot in (49,53):
                raw["joints"][foot+1]["xyz"] = list(raw["joints"][foot]["xyz"])
            self.check_values(studio_body.read(raw,frame), knee_spread_mm=200,
                              ankle_spread_mm=200, toe_spread_mm=200)
            l, r = raw["joints"][49], raw["joints"][53]
            l["xyz"], r["xyz"] = r["xyz"], l["xyz"]
            self.check_values(studio_body.read(raw, frame), ankle_spread_mm=-200,
                              toe_spread_mm=200, knee_spread_mm=200)

    def test_chain_positions_follow_heading_and_signed_swing(self):
        angles = dict(heading=112, origin=(4.5, -.2, -6.3))
        self.check_values(self.measured(shoulder=(30, 6), **angles),
                          left_shoulder_mm=0, left_elbow_mm=180, left_wrist_mm=-20,
                          right_shoulder_mm=200, right_elbow_mm=20, right_wrist_mm=20)
        self.check_values(self.measured(shoulder=(-30, 6), stride=-1, **angles),
                          left_shoulder_mm=200, left_elbow_mm=20, left_wrist_mm=220,
                          right_shoulder_mm=0, right_elbow_mm=180, right_wrist_mm=180)
        raw, frame = pose(**angles)
        raw["joints"][30]["xyz"] = raw["joints"][29]["xyz"]
        self.assertIsNone(studio_body.read(raw, frame))

    def test_degenerate_axes_and_clock_do_not_make_curves(self):
        for v in (False, -1, "1", 2.5, None):
            with self.subTest(tick=v):
                self.assertIsNone(studio_body.read(*pose(tick=v)))
        raw, frame = pose()
        joints=raw["joints"]
        joints[3]["xyz"] = joints[0]["xyz"]
        self.assertIsNone(studio_body.read(raw, frame))
        raw, frame = pose()
        joints = raw["joints"]
        joints[5]["xyz"] = [(x+y)/2 for x,y in zip(joints[7]["xyz"], joints[8]["xyz"])]
        self.assertIsNone(studio_body.read(raw, frame))

    def test_known_peak_to_peak_spans(self):
        def spans(rows):
            return {key: max(row[key] for row in rows) - min(row[key] for row in rows)
                    for key in rows[0]}

        torso = [self.measured(hip=(10*k, 3*k), shoulder=(-15*k, 5*k), eyes=(2*k, -k),
                               rise=k, tick=k+1) for k in (-1, 0, 1)]
        self.check_values(spans(torso), hip_yaw=20, shoulder_yaw=30, head_yaw=4,
                          hip_roll=6, shoulder_roll=10, head_roll=2,
                          relative_yaw=50, relative_roll=4,
                          hip_height_mm=20, chest_height_mm=12, head_height_mm=4)
        limbs = [self.measured(stride=k, tick=k+1) for k in (-1, 0, 1)]
        self.check_values(spans(limbs), left_wrist_mm=40, right_wrist_mm=360,
                          left_ankle_mm=600, right_ankle_mm=0, left_arm=73.73979529,
                          right_thigh=73.73979529, left_elbow=90, right_knee=73.73979529)

    def test_shoulder_and_hip_are_independent(self):
        self.check_values(self.measured(shoulder=(16, -7)), hip_yaw=0, hip_roll=0,
                          shoulder_yaw=16, shoulder_roll=-7, relative_yaw=16, relative_roll=-7)
        self.check_values(self.measured(hip=(16, -7)), shoulder_yaw=0, shoulder_roll=0,
                          hip_yaw=16, hip_roll=-7, relative_yaw=-16, relative_roll=7)
        self.check_values(self.measured(hip=(179, 0), shoulder=(-179, 0)), relative_yaw=2)

    def test_heading_and_translation_cancel_for_every_channel(self):
        angles = dict(hip=(12, -3), shoulder=(-17, 6), eyes=(7, -4))
        fixed = self.measured(**angles)
        for heading in (0, 90, -90, 37, -135, 179):
            with self.subTest(heading=heading):
                origin = (2.5, -.27, 7.1)
                raw, frame = pose(**angles, heading=heading, origin=origin)
                self.check_values(studio_body.read(raw, frame), **fixed)
                # Ordinary CPU receipts carry the instance position and scale.
                raw["motion"].pop("level")
                raw["pos_scale"] = raw.pop("level_origin_m") + [1.]
                self.check_values(studio_body.read(raw, frame), **fixed)

    def test_incomplete_evidence_never_produces_curves(self):
        def malformed_digest(raw, frame):
            raw["motion"]["pose_rows_sha256"] = frame["pose_hash"] = "bad"

        for label, change in {
            "missing camera": lambda r, f: f.pop("camera_status"),
            "unverified camera": lambda r, f: f.update(camera_status="mismatch"),
            "missing digest": lambda r, f: r["motion"].pop("pose_rows_sha256"),
            "changed digest": lambda r, f: f.update(pose_hash="ba"*32),
            "malformed digest": malformed_digest,
            "missing tick": lambda r, f: r.pop("tick"),
            "changed tick": lambda r, f: f.update(tick=1),
            "missing heading": lambda r, f: r.pop("heading_deg"),
            "nonfinite heading": lambda r, f: r.update(heading_deg=math.inf),
            "missing route origin": lambda r, f: r.pop("level_origin_m"),
            "nonfinite origin": lambda r, f: r.update(level_origin_m=[math.nan, 0, 0]),
            "missing joint": lambda r, f: r["joints"].pop(),
            "wrong landmark": lambda r, f: r["joints"][47].update(name="LeftFoot"),
            "missing position": lambda r, f: r["joints"][10].pop("xyz"),
            "nonfinite wrist": lambda r, f: r["joints"][31].update(xyz=[0, 0, -math.inf]),
            "collapsed eyes": lambda r, f: r["joints"][7].update(xyz=r["joints"][8]["xyz"]),
            "collapsed shin": lambda r, f: r["joints"][49].update(xyz=r["joints"][48]["xyz"]),
        }.items():
            with self.subTest(label=label):
                raw, frame = pose()
                change(raw, frame)
                self.assertIsNone(studio_body.read(raw, frame))


    @staticmethod
    def skull_pose(heading=0, pitch=14):
        raw, frame = pose(heading=heading, eyes=(-2,3))
        for i in range(6):
            raw["joints"][i]["parent"] = i-1 if i else None

        def rotation(axis, degrees):
            c,s = math.cos(math.radians(degrees)/2), math.sin(math.radians(degrees)/2)
            result = [0.,0.,0.,c]
            result[axis] = s
            return result

        # Independent Y(-X)Z matrices for the final native palette.
        def basis(yaw, tilt, roll):
            y,x,z = map(math.radians, (yaw,-tilt,roll))
            c,s = math.cos(y),math.sin(y)
            u,v = math.cos(x),math.sin(x)
            a,b = math.cos(z),math.sin(z)
            return [[c*a+s*v*b, -c*b+s*v*a, s*u, 0.],
                    [u*b, u*a, -v, 0.],
                    [-s*a+c*v*b, s*b+c*v*a, c*u, 0.]]

        rows = []
        for i in range(128):
            rows.extend(basis(13 if i==0 else 19, pitch if i>=4 else 0, -6 if i>=5 else 0))
        qs = [rotation(0,0) for _ in range(55)]
        qs[0],qs[1],qs[4],qs[5] = rotation(1,13),rotation(1,6),rotation(0,-pitch),rotation(2,-6)
        raw.update(instance_xyzw=rotation(1,heading+4),local_xyzw=qs,skin_rows=rows)
        packed = b"".join(struct.pack("<4f",*row) for row in rows)
        frame["pose_hash"] = raw["motion"]["pose_rows_sha256"] = hashlib.sha256(packed).hexdigest()
        return raw,frame

    def test_skull_chain_and_placement(self):
        for heading in (0, 35, -96, 170):
            raw,frame = self.skull_pose(heading)
            raw["local_xyzw"][2] = [0,0,0,-1]
            raw["local_xyzw"][7] = [.6,0,0,.8]  # eye aim is independent
            self.check_values(studio_body.read(raw,frame),skull_yaw=23,skull_pitch=14,skull_roll=-6,
                              head_yaw=-2,head_roll=3)
            frame["camera_status"] = "mismatch"
            self.assertIsNone(studio_body.read(raw,frame))

    def test_old_or_untrusted_skull_keeps_complete_eye_estimate(self):
        legacy = studio_body.read(*pose(eyes=(-2,3)))
        self.assertFalse(any(k.startswith("skull_") for k in legacy))
        for damage in (lambda r:r.pop("instance_xyzw"),lambda r:r.pop("local_xyzw"),
                       lambda r:r.pop("skin_rows"),lambda r:r["skin_rows"][-1].__setitem__(0,1.),
                       lambda r:r["joints"][4].update(name="Spine"),
                       lambda r:r["joints"][5].update(parent=3),
                       lambda r:r["local_xyzw"].pop(),
                       lambda r:r["local_xyzw"].__setitem__(2,[0,0,0,0]),
                       lambda r:r["local_xyzw"].__setitem__(3,[0,True,0,0]),
                       lambda r:r["local_xyzw"].__setitem__(5,[0,0,0,1]),
                       lambda r:r.update(instance_xyzw=[math.nan,0,0,1])):
            raw,frame = self.skull_pose()
            damage(raw)
            self.assertEqual(studio_body.read(raw,frame),legacy)
        self.assertEqual(studio_body.read(*self.skull_pose(pitch=90)),legacy)


if __name__ == "__main__":
    unittest.main()

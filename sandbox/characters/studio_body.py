# SPDX-License-Identifier: Apache-2.0
"""Measure simultaneous motion of the fitted body in the heading frame.

The hip and shoulder lines are estimated from the rig joint centres.
The eye sockets provide a fallback estimate, independent of eye aim. Signs are
anatomical left positive across the body, +Y up and +Z forward.
"""
import hashlib
import math
import re
import struct


_JOINTS = {
    0: "Hips", 3: "Spine2", 5: "Head", 7: "LeftEye", 8: "RightEye",
    10: "LeftArm", 11: "LeftForeArm", 12: "LeftHand",
    29: "RightArm", 30: "RightForeArm", 31: "RightHand",
    47: "LeftUpLeg", 48: "LeftLeg", 49: "LeftFoot", 50: "LeftToeBase",
    51: "RightUpLeg", 52: "RightLeg", 53: "RightFoot", 54: "RightToeBase",
}


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def _pair(a, b):
    x, y, z = _sub(a, b)
    span = math.hypot(x, z)
    if span < 1e-5:
        raise ValueError("Missing left and right landmarks")
    return math.degrees(math.atan2(-z, x)), math.degrees(math.atan2(y, span))


def _chest_line(joints, world):
    """Clavicle roots move with Spine2. Arm pivots also include clavicle swing."""
    for i, name, parent in ((9, "LeftShoulder", 3), (28, "RightShoulder", 3),
                            (10, "LeftArm", 9), (29, "RightArm", 28)):
        row = joints[i]
        if not isinstance(row, dict) or row.get("name") != name or row.get("parent") != parent:
            return None
        if i in (9, 28):
            xyz = row.get("xyz")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3 or any(type(v) not in (int, float) for v in xyz):
                return None
    try:
        return _pair(world(9), world(28))
    except (ArithmeticError, TypeError, ValueError, KeyError):
        # Preserve the existing three lines if either chest landmark is unusable.
        return None


def sample(raw):
    """Report degrees and millimetres without integrating a commanded speed."""
    heading = math.radians(raw["heading_deg"])
    sn, cs = math.sin(heading), math.cos(heading)
    origin = raw.get("level_origin_m")
    if origin is None:
        origin = raw.get("pos_scale", (0., 0., 0.))[:3]
    if len(raw["joints"]) != 55 or any(raw["joints"][i]["name"] != name
                                       for i, name in _JOINTS.items()):
        raise ValueError("Expected the registered 55-joint order")

    def world(index):
        p = raw["joints"][index]["xyz"]
        x, y, z = _sub(p, origin)
        if not all(math.isfinite(v) for v in (x, y, z, heading)):
            raise ValueError("Non-finite joint position")
        return cs*x-sn*z, y, cs*z+sn*x

    pelvis, shoulders, eyes = [_pair(world(i), world(j)) for i,j in ((47,51), (10,29), (7,8))]
    hip, chest, head = world(0), world(3), world(5)
    # The keyed stair camera moves by -stage_y_m as the local tread origin
    # changes. Compensate the three height channels once, like visible speed.
    # Floor and legacy receipts retain their original height coordinates.
    stage_y = raw.get("stage_y_m", 0.) if raw.get("studio_floor") is False else 0.
    if type(stage_y) not in (int, float) or not math.isfinite(stage_y):
        raise ValueError("Invalid keyed stage offset")
    eye = tuple((a+b)/2 for a,b in zip(world(7),world(8)))
    gaze_axis = _sub(eye,head)
    if math.hypot(*gaze_axis) < 1e-5 or math.dist(chest,hip)<1e-5:
        raise ValueError("Missing head or torso axis")
    face_pitch = math.degrees(math.atan2(gaze_axis[1],math.hypot(gaze_axis[0],gaze_axis[2])))
    q = dict(
        hip_yaw=pelvis[0], hip_roll=pelvis[1],
        shoulder_yaw=shoulders[0], shoulder_roll=shoulders[1],
        shoulder_side_mm=500*(world(10)[0]+world(29)[0]),
        shoulder_height_mm=500*(world(10)[1]+world(29)[1]+2*stage_y),
        relative_yaw=math.remainder(shoulders[0]-pelvis[0], 360.),
        relative_roll=math.remainder(shoulders[1]-pelvis[1], 360.),
        head_yaw=eyes[0], head_roll=eyes[1], face_pitch=face_pitch,
        hip_side_mm=1000*hip[0], hip_height_mm=1000*(hip[1]+stage_y),
        chest_side_mm=1000*chest[0], chest_height_mm=1000*(chest[1]+stage_y),
        head_side_mm=1000*head[0], head_height_mm=1000*(head[1]+stage_y),
        spine_lean=math.degrees(math.atan2(chest[2]-hip[2],chest[1]-hip[1])))
    line = _chest_line(raw["joints"], world)
    if line is not None:
        q.update(chest_yaw=line[0], chest_roll=line[1])

    # Signed across the body, perpendicular to the actual heading.
    # Preserve a real crossover. Projected pixels also include stride depth.
    for key, left in (("knee", 48), ("ankle", 49), ("toe", 50)):
        q[key+"_spread_mm"] = 1000*(world(left)[0] - world(left+4)[0])

    def bend(a, b):
        norm = math.hypot(*a)*math.hypot(*b)
        if norm < 1e-5:
            raise ValueError("Missing limb segments")
        dot = sum(x*y for x,y in zip(a,b))/norm
        return math.degrees(math.acos(min(1.,max(-1.,dot))))

    for side, top, thigh in (("left",10,47), ("right",29,51)):
        shoulder, elbow, hand = [world(top+i) for i in range(3)]
        upper = _sub(elbow, shoulder)
        lower = _sub(hand, elbow)
        femur = _sub(world(thigh+1), world(thigh))
        shin = _sub(world(thigh+2), world(thigh+1))
        q[side+"_arm"] = math.degrees(math.atan2(upper[2], -upper[1]))
        q[side+"_forearm"] = math.degrees(math.atan2(lower[2], -lower[1]))
        q[side+"_elbow"] = bend(upper, lower)
        q[side+"_knee"] = bend(femur, shin)
        q[side+"_shoulder_mm"] = 1000*(shoulder[2]-hip[2])
        q[side+"_elbow_mm"] = 1000*(elbow[2]-hip[2])
        q[side+"_wrist_mm"] = 1000*(hand[2]-hip[2])
        q[side+"_wrist_out_mm"] = (1. if side=="left" else -1.)*1000*(hand[0]-hip[0])
        q[side+"_thigh"] = math.degrees(math.atan2(femur[2],-femur[1]))
        q[side+"_ankle_mm"] = 1000*(world(thigh+2)[2]-hip[2])
    return q


def _unit4(q):
    if (not isinstance(q,(list,tuple)) or len(q)!=4
            or any(type(x) not in (float,int) or not math.isfinite(x) for x in q)):
        raise ValueError("Missing fitted rotation")
    length=math.hypot(*q)
    if abs(length-1.)>1.e-4:
        raise ValueError("Non-unit fitted rotation")
    return tuple(x/length for x in q)


def _compose(q,p):
    x,y,z,w=q
    i,j,k,s=p
    return (w*i+x*s+y*k-z*j, w*j+y*s+z*i-x*k,
            w*k+z*s+x*j-y*i, w*s-x*i-y*j-z*k)


def _basis(q):
    x,y,z,w=q
    return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))


def _skull(raw):
    """Compose Hips through Head, excluding eye aim. Only for verified read()."""
    try:
        qs=raw["local_xyzw"]
        rows=raw["skin_rows"]
        if (len(qs)!=55 or len(rows)!=384 or type(raw["heading_deg"]) not in (int,float)
                or any(len(row)!=4 for row in rows)):
            return {}
        packed=struct.pack("<1536f",*(v for row in rows for v in row))
        if hashlib.sha256(packed).hexdigest()!=raw["motion"]["pose_rows_sha256"]:
            return {}
        q=(0.,0.,0.,1.)
        for i,name in enumerate(("Hips","Spine","Spine1","Spine2","Neck","Head")):
            joint=raw["joints"][i]
            parent=joint["parent"]
            expected = i-1 if i else None
            if joint["name"]!=name or type(parent) is not type(expected) or parent!=expected:
                return {}
            q=_compose(q,_unit4(qs[i]))
            # Each native live-bone matrix maps bind to pose before placement.
            for row,axis in zip(rows[3*i:3*i+3],_basis(q),strict=True):
                if not all(type(a) in (int,float) and abs(a-b)<2.e-5
                           for a,b in zip(row[:3],axis,strict=True)):
                    return {}
        half=math.radians(raw["heading_deg"])*-.5
        facing=_compose((0.,math.sin(half),0.,math.cos(half)),_unit4(raw["instance_xyzw"]))
        m=_basis(_compose(facing,q))
        span=math.hypot(m[0][2],m[2][2])
        if span<1.e-6:
            return {}  # A vertical forward vector cannot separate yaw and roll.
        return dict(skull_yaw=math.degrees(math.atan2(m[0][2],m[2][2])),
                    skull_pitch=math.degrees(math.atan2(m[1][2],span)),
                    skull_roll=math.degrees(math.atan2(m[1][0],m[1][1])))
    except (ArithmeticError,KeyError,TypeError,ValueError,IndexError,struct.error):
        return {}


def read(raw, frame):
    """For old or incomplete takes omit the curves and leave playback usable."""
    try:
        if (frame.get("camera_status") != "verified"
                or not re.fullmatch(r"[0-9a-f]{64}", frame.get("pose_hash") or "")
                or type(raw["tick"]) is not int or raw["tick"] < 0
                or type(frame["tick"]) is not int or raw["tick"] != frame["tick"]
                or raw["motion"]["pose_rows_sha256"] != frame["pose_hash"]
                or (raw["motion"].get("level", {}).get("route", "steady") != "steady"
                    and not raw.get("level_origin_m"))):
            return None
        values = sample(raw)
        # Preserve the original landmark curves for any mixed-generation pair.
        values.update(_skull(raw))
        if all(math.isfinite(v) for v in values.values()):
            return values
    except (ArithmeticError, AttributeError, TypeError, IndexError, ValueError, KeyError):
        pass
    return None

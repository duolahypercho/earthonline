"""Author the game's A-pose rig in metres, with optional two-bone IK."""

import math

import bpy
from mathutils import Quaternion, Vector


SIDES = (("Left", "L", 1), ("Right", "R", -1))
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
JOINT_NAMES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "Jaw", "LeftEye", "RightEye"]
for side, _, _ in SIDES:
    JOINT_NAMES.extend(side + part for part in ("Shoulder", "Arm", "ForeArm", "Hand"))
    JOINT_NAMES.extend(f"{side}Hand{digit}{j}" for digit in DIGITS for j in (1, 2, 3))
for side, _, _ in SIDES:
    JOINT_NAMES.extend(side + part for part in ("UpLeg", "Leg", "Foot", "ToeBase"))


def _point(x, y, z):
    """Map the native Y-up, +Z-facing figure to Blender Z-up, -Y-facing."""
    return Vector((x, -z, y))


def _hand(bone, side, sign, wrist):
    distal = _point(sign * 0.68, -0.733212, 0)
    palm = _point(-sign * 0.733212, -0.68, 0)
    forward = _point(0, 0, 1)

    def at(d, n, z):
        return wrist + (distal * d + palm * n + forward * z) * 0.001

    hand = side + "Hand"
    bone(hand, wrist, at(92, 0, 0), side + "ForeArm", roll=palm)
    # Four endpoints per digit. Knuckles follow the arch of the palm.
    chains = [[at(24, 5, 21), at(43, 11, 43), at(63, 18, 57), at(82, 24, 62)]]
    for base, z, spread, lengths in (
        (91, 31, 1, (38, 23, 18)),
        (96, 10, 0, (43, 25, 19)),
        (92, -11, -1, (40, 24, 18)),
        (82, -30, -2, (30, 19, 16)),
    ):
        chains.append([at(base + sum(lengths[:j]), n, z + spread * j) for j, n in enumerate((0, 3, 10, 19))])
    for digit, chain in zip(DIGITS, chains):
        parent = hand
        for j, (start, end) in enumerate(zip(chain, chain[1:]), 1):
            name = f"{hand}{digit}{j}"
            # Flexion is positive local X on both hands.
            bend = palm * 0.4 - forward if digit == "Thumb" else palm
            bone(name, start, end, parent, "Fingers", roll=bend)
            parent = name


def _limb(bone, parent, upper, lower, a, b, c):
    # The pole lies in the bind triangle. Orient each local X towards it
    # so switching on IK doesn't twist the sleeve or trouser leg.
    direction = (c - a).normalized()
    bend = ((b - a) - direction * (b - a).dot(direction)).normalized()
    normal = bend.cross(direction).normalized()
    bone(upper, a, b, parent, roll=normal)
    bone(lower, b, c, upper, roll=normal)
    return b + bend * 0.36


def _drive_ik(constraint, rig, control):
    driver = constraint.driver_add("influence").driver
    driver.type = "AVERAGE"
    var = driver.variables.new()
    var.type = "SINGLE_PROP"
    var.targets[0].id = rig
    var.targets[0].data_path = control.path_from_id('["IK"]')


def _wire(name, paths):
    """Pose widgets live on the rig only and never enter the rendered scene."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    for path in paths:
        line = curve.splines.new("POLY")
        line.points.add(len(path) - 1)
        for p, xyz in zip(line.points, path):
            p.co = (*xyz, 1)
        line.use_cyclic_u = True
    return bpy.data.objects.new(name, curve)


def build_armature():
    """Return an active armature in object mode. No mesh or action is needed."""
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    data = bpy.data.armatures.new("Human")
    rig = bpy.data.objects.new("Human", data)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    rig.show_in_front = True
    data.display_type = "STICK"
    groups = {name: data.collections.new(name) for name in ("Body", "Face", "Fingers", "Controls")}
    bpy.ops.object.mode_set(mode="EDIT")
    bones = data.edit_bones

    def bone(name, head, tail, parent, group="Body", roll=None):
        b = bones.new(name)
        b.head, b.tail = head, tail
        b.use_deform = group != "Controls"
        if parent:
            b.parent = bones[parent]
            b.use_connect = b.use_deform and (head - b.parent.tail).length < 1e-6
        if roll is not None:
            b.align_roll(roll)
        groups[group].assign(b)
        return b

    bone("Root", Vector(), _point(0, 0.14, 0), None, "Controls")
    parent = "Root"
    start = _point(0, 0.93, 0)
    for name, y, z in (("Hips", 1.055, 0), ("Spine", 1.197, 0), ("Spine1", 1.338, 0),
                       ("Spine2", 1.464, 0), ("Neck", 1.535, 0.020), ("Head", 1.79, 0.020)):
        end = _point(0, y, z)
        bone(name, start, end, parent, roll=_point(0, 0, 1))
        parent, start = name, end
    bone("Jaw", _point(0, 1.615, 0.013), _point(0, 1.549, 0.105), "Head", "Face")
    for side, _, k in SIDES:
        bone(side + "Eye", _point(k * 0.034, 1.658, 0.098), _point(k * 0.034, 1.658, 0.122), "Head", "Face")

    limbs = []
    for side, suffix, k in SIDES:
        shoulder = _point(k * 0.185, 1.435, 0)
        elbow = _point(k * 0.412, 1.250, -0.014)
        wrist = _point(k * 0.603, 1.061, 0.028)
        bone(side + "Shoulder", _point(k * 0.049, 1.406, 0), shoulder, "Spine2")
        pole = _limb(bone, side + "Shoulder", side + "Arm", side + "ForeArm", shoulder, elbow, wrist)
        _hand(bone, side, k, wrist)
        limbs.append((side + "Hand", "IK-Hand." + suffix, "Pole-Elbow." + suffix, pole))
    for side, suffix, k in SIDES:
        hip = _point(k * 0.092, 0.910, 0)
        knee = _point(k * 0.109, 0.510, 0.020)
        ankle = _point(k * 0.116, 0.095, 0)
        toe = _point(k * 0.116, 0.043, 0.183)
        pole = _limb(bone, "Hips", side + "UpLeg", side + "Leg", hip, knee, ankle)
        bone(side + "Foot", ankle, toe, side + "Leg")
        # The sole contact stays on the ground while the heel rises.
        # The toe needs a small relative translation around that contact.
        toe_bone = bone(side + "ToeBase", toe, _point(k * 0.116, 0.036, 0.215), side + "Foot")
        toe_bone.use_connect = False
        limbs.append((side + "Foot", "IK-Foot." + suffix, "Pole-Knee." + suffix, pole))
    for end, target, pole_name, pole in limbs:
        tip = bones[end]
        handle = bone(target, tip.head.copy(), tip.tail.copy(), "Root", "Controls")
        handle.roll = tip.roll
        bone(pole_name, pole, pole + _point(0, 0.08, 0), "Root", "Controls")
    bpy.ops.object.mode_set(mode="OBJECT")

    ring = _wire("Human control ring", [[(math.cos(i * math.tau / 32), 0, math.sin(i * math.tau / 32)) for i in range(32)]])
    diamond = _wire("Human pole", [[(a, b, 0) for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1))],
                                   [(a, 0, b) for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1))]])

    def widget(name, shape, size, palette):
        pb = rig.pose.bones[name]
        pb.bone.color.palette = palette
        pb.custom_shape = shape
        pb.use_custom_shape_bone_size = False
        pb.custom_shape_scale_xyz = (size,) * 3
        return pb

    widget("Root", ring, 0.32, "THEME09")
    for end, target, pole_name, _ in limbs:
        palette = "THEME04" if target.endswith(".L") else "THEME01"
        control = widget(target, ring, 0.078 if "Hand" in end else 0.095, palette)
        widget(pole_name, diamond, 0.045, palette)
        control["IK"] = 0.0
        control.id_properties_ui("IK").update(min=0.0, max=1.0, description="0 for FK, 1 to follow this target and pole")
        tip = rig.pose.bones[end]
        ik = tip.parent.constraints.new("IK")
        ik.target, ik.subtarget = rig, target
        ik.pole_target, ik.pole_subtarget = rig, pole_name
        ik.chain_count = 2
        ik.use_stretch = False
        _drive_ik(ik, rig, control)
        follow = tip.constraints.new("COPY_ROTATION")
        follow.target, follow.subtarget = rig, target
        follow.target_space = follow.owner_space = "POSE"
        _drive_ik(follow, rig, control)
    bpy.context.view_layer.update()
    return rig


def rest_pose(rig):
    """Relax the arms and settle onto the left leg without changing the bind pose."""
    if "Crowd stance" in rig:
        # (--shared-skeleton) the crowd's own idle frame on the crowd bind.
        import original_refit
        return original_refit.stance(rig)
    poses = rig.pose.bones
    for _, suffix, _ in SIDES:
        for target in ("IK-Hand.", "IK-Foot."):
            poses[target + suffix]["IK"] = 0.0

    # Specify the overall tilt of each bone relative to its bind orientation
    # in game axes, then take out the parent's tilt to obtain local FK keys.
    tilts = {"Root": Quaternion()}

    def turn(name, x=0, y=0, z=0):
        pose = poses[name]
        basis = pose.bone.matrix_local.to_quaternion()
        tilt = (Quaternion(_point(1, 0, 0), math.radians(x))
                @ Quaternion(_point(0, 1, 0), math.radians(y))
                @ Quaternion(_point(0, 0, 1), math.radians(z)))
        pose.rotation_quaternion = basis.inverted() @ tilts[pose.parent.name].inverted() @ tilt @ basis
        tilts[name] = tilt

    hips = poses["Hips"]
    hips.location = hips.bone.matrix_local.to_quaternion().inverted() @ _point(0.034, -0.0018, 0)
    turn("Hips", z=1.3)
    turn("Spine", z=0.6)
    turn("Spine1", y=1, z=-0.7)
    turn("Spine2", y=2, z=-1.4)
    turn("Neck", y=0.5)
    turn("Head", x=1, y=-3, z=0.6)
    for side, _, k in SIDES:
        turn(side + "Shoulder", y=2, z=-1.4)
        turn(side + "Arm", x=3 + k, z=-39 * k)
        turn(side + "ForeArm", x=-7 + 2 * k, z=-45 * k)
        turn(side + "Hand", x=-4 + 2 * k, z=-42 * k)
        for i, digit in enumerate(DIGITS):
            for j, bend in enumerate((2.5, 6.0, 2.0), 1):
                finger = poses[f"{side}Hand{digit}{j}"]
                finger.rotation_quaternion = Quaternion((1, 0, 0), math.radians(bend * (0.5 + i * 0.25)))
    # Counter-rotate the feet to leave both soles flat. The right shoe is
    # 42 mm ahead of the left, with a little more flex in that knee.
    turn("LeftUpLeg", z=-2.3)
    turn("LeftLeg", z=-2.3)
    turn("LeftFoot", y=5)
    turn("RightUpLeg", x=-5, z=-1.5)
    turn("RightLeg", x=-1, z=-1.5)
    turn("RightFoot", y=-7)
    rig.update_tag()
    bpy.context.view_layer.update()

    # The inactive handles should be where an animator expects to grab them.
    for side, suffix, _ in SIDES:
        for part, joint in (("Hand", "Elbow"), ("Foot", "Knee")):
            tip = poses[side + part]
            poses[f"IK-{part}.{suffix}"].matrix = tip.matrix.copy()
            start, mid = tip.parent.parent.head, tip.parent.head
            axis = (tip.head - start).normalized()
            bend = mid - start - axis * axis.dot(mid - start)
            pole = poses[f"Pole-{joint}.{suffix}"]
            matrix = pole.matrix.copy()
            matrix.translation = mid + bend.normalized() * 0.36
            pole.matrix = matrix
    bpy.context.view_layer.update()

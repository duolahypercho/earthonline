"""An unkeyed standing pose for stills and the start of a performance."""
import math

import bpy
from mathutils import Quaternion, Vector

from original_rig import DIGITS, SIDES, _point


def turn(pitch=0, yaw=0, roll=0):
    """A rotation in character axes, measured in degrees."""
    return (Quaternion(_point(0, 1, 0), math.radians(yaw))
            @ Quaternion(_point(1, 0, 0), math.radians(pitch))
            @ Quaternion(_point(0, 0, 1), math.radians(roll)))


def _place_knee(hip, ankle, thigh, shin):
    # The bend plane faces just outside the second toe. The stance leg is
    # near extension while the unloaded knee has room to flex.
    axis = ankle - hip
    distance = axis.length
    along = (distance**2 + thigh**2 - shin**2) / (2 * distance)
    axis.normalize()
    pole = _point(0.09 if ankle.x > 0 else -0.14, 0, 1)
    normal = (pole - axis * axis.dot(pole)).normalized()
    return hip + axis * along + normal * math.sqrt(max(0., thigh**2 - along**2))


def relax(rig):
    """Set a repeatable FK stance, align the inactive IK handles and keep the bind intact."""
    if "Crowd stance" in rig:
        # (--shared-skeleton) the crowd's own idle frame on the crowd bind.
        import original_refit
        return original_refit.stance(rig)
    bones = rig.pose.bones
    rotations = {"Root": Quaternion()}
    for _, suffix, _ in SIDES:
        for target in ("IK-Hand.", "IK-Foot."):
            bones[target + suffix]["IK"] = 0.0

    def set_world(name, rotation):
        bone = bones[name]
        basis = bone.bone.matrix_local.to_quaternion()
        local = rotations[bone.parent.name].inverted() @ rotation
        bone.rotation_quaternion = basis.inverted() @ local @ basis
        rotations[name] = rotation

    # The hip slides onto the left foot. Counter-tilt the ribcage, then
    # level the eyes independently of the line through the shoulders.
    hips = bones["Hips"]
    shift = _point(0.034, -0.005, -0.005)
    hips.location = hips.bone.matrix_local.to_quaternion().inverted() @ shift
    set_world("Hips", turn(0, 3, 2.5))
    set_world("Spine", turn(0, 1.5, 1.0))
    set_world("Spine1", turn(-1.8, -1, -0.6))
    set_world("Spine2", turn(-1.0, -3.6, -2.3))
    set_world("Neck", turn(4.0, -2.5, -1.0))
    set_world("Head", turn(1.5, -1.5, 1.1))
    for side, _, k in SIDES:
        set_world(side + "Shoulder", turn(0, -4.0 - 2.4*k, -1.5 - 2.0*k))
        set_world(side + "Arm", turn(6.5 - k, 2*k, -37*k - 1.5))
        set_world(side + "ForeArm", turn(-12.5 - 2*k, -4*k, -45*k - 1))
        set_world(side + "Hand", turn(-8.5 - 3*k, -11*k, -44*k))
        # Flexion increases towards the little finger. The thumb rests
        # against the index instead of following the longer fingers.
        for digit, arc in zip(DIGITS, ((4, 6, 4), (4, 10, 3), (6, 13, 4), (8, 15, 6), (9, 18, 7))):
            for j, angle in enumerate(arc, 1):
                bone = bones[f"{side}Hand{digit}{j}"]
                bone.rotation_quaternion = Quaternion((1, 0, 0), math.radians(angle * (1 + k * 0.09)))
        thigh = bones[side + "UpLeg"].bone
        shin = bones[side + "Leg"].bone
        origin = hips.bone.head_local
        hip = origin + shift + rotations["Hips"] @ (thigh.head_local - origin)
        ankle = _point(0.115 * k, 0.095, -0.035 if k > 0 else 0.075)
        knee = _place_knee(hip, ankle, thigh.length, shin.length)
        set_world(side + "UpLeg", (thigh.tail_local - thigh.head_local).rotation_difference(knee - hip))
        set_world(side + "Leg", (shin.tail_local - shin.head_local).rotation_difference(ankle - knee))
        set_world(side + "Foot", turn(yaw=8*k - 2))
    rig.update_tag()
    bpy.context.view_layer.update()
    for side, suffix, _ in SIDES:
        for part, joint in (("Hand", "Elbow"), ("Foot", "Knee")):
            tip = bones[side + part]
            bones[f"IK-{part}.{suffix}"].matrix = tip.matrix.copy()
            start, mid = tip.parent.parent.head, tip.parent.head
            axis = (tip.head - start).normalized()
            bend = mid - start - axis * axis.dot(mid - start)
            pole = bones[f"Pole-{joint}.{suffix}"]
            matrix = pole.matrix.copy()
            matrix.translation = mid + bend.normalized() * 0.36
            pole.matrix = matrix
    bpy.context.view_layer.update()

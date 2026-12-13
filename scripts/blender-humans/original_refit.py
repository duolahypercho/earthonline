"""(--shared-skeleton) Put the authored character on the crowd's skeleton.

The game's cook moves every generated body onto the crowd bind of its sex
with one affine map per joint (native/eo-agents/src/humans/refit.rs), so
the crowd's clips play on it unchanged. The original_human example writes
those maps to refit.json, and the crowd's clips on that bind to
motion.json, beside source.json. The face and body are still authored in
the generated rest frame, where every measurement in these scripts lives;
this module then applies the cook's blend before the GLB is written:

- every vertex and shape key moves by its own skin weights over the
  joints' moves: the torso joints' stretch taken at the vertex's own
  height, the others' affine maps (carry; refit.json's samples check it
  against the cook);
- each shoe's toe flex is weighted again around the crowd toe joint;
- each deform bone moves onto its crowd joint: tails and rolls follow the
  bone's own map, limb rolls face the bend as original_rig builds them,
  and the IK handles and poles follow;
- the hair, hung on the head, moves with the head;
- standing stills take the crowd's idle frame instead of the generated
  rig's hand-set stance (original_rig.rest_pose and original_pose.relax
  hand over to stance()).
"""
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from original_rig import JOINT_NAMES, SIDES, _point

# Game axes (Y up, +Z forward) to Blender's, as original_rig._point.
AXES = Matrix.Rotation(math.pi / 2, 4, 'X')
FEET = ((JOINT_NAMES.index("LeftFoot"), 0), (JOINT_NAMES.index("RightFoot"), 1))


def load(folder):
    refit = json.loads((folder / "refit.json").read_text())
    motion = json.loads((folder / "motion.json").read_text())
    assert len(refit["maps"]) == len(JOINT_NAMES) == len(motion["pivots"])
    for a, b in zip(refit["crowd"], motion["pivots"]):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6, "refit.json and motion.json name different binds"
    # The cook moved these points: this blend must land them in the same place.
    for s in refit["samples"]:
        pairs = [(np.array([j]), np.array([w])) for j, w in zip(s["joints"], s["weights"])]
        got = carry(refit, np.array([s["p"]], float), pairs)[0]
        assert np.abs(got - np.array(s["out"])).max() < 2e-5, ("refit differs from the cook", s, got)
    return refit, motion


def _at(level, y):
    """refit.rs Levels::at: linear between three knots, `slope` beyond them."""
    (y0, v0), (y1, v1), (y2, v2) = level["knots"]
    s = level["slope"]
    return np.where(y <= y0, v0 + (y - y0) * s,
                    np.where(y <= y1, v0 + (y - y0) * (v1 - v0) / (y1 - y0),
                             np.where(y <= y2, v1 + (y - y1) * (v2 - v1) / (y2 - y1),
                                      v2 + (y - y2) * s)))


def carry(refit, points, pairs):
    """Game-axes rest points moved as the cook moves them (refit.rs point):
    `pairs` of (joint per point, weight per point), the weights summing to
    one. Torso joints take the torso stretch at each point's own height."""
    torso = refit["torso"]
    stretched = np.zeros(len(JOINT_NAMES), bool)
    stretched[torso["joints"]] = True
    y = points[:, 1]
    field = np.stack([_at(torso["width"], y) * points[:, 0], _at(torso["rise"], y),
                      points[:, 2] + _at(torso["depth"], y)], axis=1)
    table = np.array(refit["maps"])
    linear = table[:, :9].reshape(-1, 3, 3).transpose(0, 2, 1)
    out = np.zeros_like(points)
    for joints, w in pairs:
        moved = np.einsum("nij,nj->ni", linear[joints], points) + table[joints, 9:]
        out += w[:, None] * np.where(stretched[joints][:, None], field, moved)
    return out


def native(points):
    """Blender axes to game axes (the inverse of original_rig._point)."""
    return np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)


def blender(points):
    return np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)


def maps(refit):
    """Each joint's map in Blender axes."""
    out = []
    for m in refit["maps"]:
        c = m[:9]
        native = Matrix(((c[0], c[3], c[6], m[9]),
                         (c[1], c[4], c[7], m[10]),
                         (c[2], c[5], c[8], m[11]),
                         (0., 0., 0., 1.)))
        out.append(AXES @ native @ AXES.inverted())
    return out


def warp(body, vertices, refit):
    """Move the mesh and its shape keys; weight the toe flex again.

    `vertices` is source.json's vertex list, whose (a, b, t) are the skin
    weights the vertex groups were made from and the game cooks with.
    Returns the largest move in metres.
    """
    mesh = body.data
    n = len(mesh.vertices)
    assert n == len(vertices)
    a = np.array([v[1][0] for v in vertices])
    b = np.array([v[1][1] for v in vertices])
    t = np.array([v[1][2] for v in vertices], float)
    t = np.where((a == b) | (t <= 0.), 0., np.minimum(t, 1.))
    pairs = [(a, 1. - t), (b, t)]

    def move(co):
        return blender(carry(refit, native(co), pairs))

    keys = mesh.shape_keys.key_blocks if mesh.shape_keys else []
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    before = co.reshape(-1, 3).copy()
    # Generated texture coordinates keep the authored box, so their metre
    # scale ("Rest metres") and every pattern below the neck stay put.
    lo, hi = before.min(axis=0), before.max(axis=0)
    mesh.use_auto_texspace = False
    mesh.texspace_location = tuple((lo + hi) / 2.)
    mesh.texspace_size = tuple((hi - lo) / 2.)
    for key in keys:
        key.data.foreach_get("co", co)
        key.data.foreach_set("co", move(co.reshape(-1, 3)).ravel())
    after = move(before)
    mesh.vertices.foreach_set("co", after.ravel())
    mesh.update()

    # The shoe flexes across the crowd's toe joint, on the ground at the ball.
    flex = refit["toe_flex"]
    groups = body.vertex_groups
    for foot, side in FEET:
        pivot, forward = (Vector(_point(*p)) for p in refit["toe"][side])
        ids = np.flatnonzero((a == foot) & (b == foot + 1))
        along = (after[ids] - np.array(pivot)) @ np.array(forward)
        w = np.round(np.clip((along + flex) / (2. * flex), 0., 1.) * 255.) / 255.
        heel, toe = groups[JOINT_NAMES[foot]], groups[JOINT_NAMES[foot + 1]]
        heel.remove(ids.tolist())
        toe.remove(ids.tolist())
        for i, weight in zip(ids.tolist(), w.tolist()):
            if weight < 1.:
                heel.add([i], 1. - weight, 'REPLACE')
            if weight > 0.:
                toe.add([i], weight, 'REPLACE')
    return float(np.linalg.norm(after - before, axis=1).max())


def bones(rig, refit):
    """Move every deform bone onto its crowd joint; the controls follow."""
    table = maps(refit)
    crowd = [Vector(_point(*p)) for p in refit["crowd"]]
    index = {name: j for j, name in enumerate(JOINT_NAMES)}
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    old = {b.name: (b.head.copy(), b.tail.copy(), b.z_axis.copy(), b.use_connect) for b in edit}
    for b in edit:
        b.use_connect = False
    for j, name in enumerate(JOINT_NAMES):
        b = edit[name]
        head, tail, z, _ = old[name]
        linear = table[j].to_3x3()
        child = next((c.name for c in b.children if old[c.name][3]), None)
        b.head = crowd[j]
        b.tail = crowd[index[child]] if child else crowd[j] + linear @ (tail - head)
        b.align_roll(linear @ z)
    # Limb rolls face the bend, so switching on IK twists nothing (as built).
    for side, suffix, _ in SIDES:
        for upper, lower in (("Arm", "ForeArm"), ("UpLeg", "Leg")):
            top, low = edit[side + upper], edit[side + lower]
            a, mid, c = top.head, top.tail, low.tail
            direction = (c - a).normalized()
            bend = ((mid - a) - direction * (mid - a).dot(direction)).normalized()
            normal = bend.cross(direction).normalized()
            top.align_roll(normal)
            low.align_roll(normal)
            part, joint = ("Hand", "Elbow") if upper == "Arm" else ("Foot", "Knee")
            tip, handle = edit[side + part], edit[f"IK-{part}.{suffix}"]
            handle.head, handle.tail, handle.roll = tip.head.copy(), tip.tail.copy(), tip.roll
            pole = edit[f"Pole-{joint}.{suffix}"]
            pole.head = mid + bend * 0.36
            pole.tail = pole.head + Vector(_point(0, 0.08, 0))
    for name, (_, _, _, connect) in old.items():
        b = edit[name]
        if connect and b.parent and (b.head - b.parent.tail).length < 1e-6:
            b.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    for j, name in enumerate(JOINT_NAMES):
        rig.data.bones[name]["Crowd joint"] = refit["crowd_names"][j]
    rig["Crowd bind"] = refit["crowd_bind"]
    rig["Head offset"] = list(_point(*refit["head"]))
    worst = max((rig.data.bones[name].head_local - crowd[j]).length for j, name in enumerate(JOINT_NAMES))
    assert worst < 1e-5, ("bone off its crowd joint, mm", worst * 1000)
    return worst


def hair(groom, refit):
    """The groom is built in the generated rest frame; carry it with the head."""
    offset = np.array(_point(*refit["head"]))
    points = groom.data.position_data
    co = np.empty(len(points) * 3, np.float32)
    points.foreach_get("vector", co)
    points.foreach_set("vector", (co.reshape(-1, 3) + offset).astype(np.float32).ravel())
    groom.data.update_tag()


def keep_stance(rig, motion):
    """Remember the crowd's first idle frame for stance()."""
    rig["Crowd stance"] = [x for row in motion["idle"][0] for x in row]
    rig["Crowd idle"] = motion["idle_role"]


def unpack(rows):
    """Baked skinning rows (game axes) to Blender-space matrices."""
    return [AXES @ Matrix((*rows[i:i + 3], (0., 0., 0., 1.))) @ AXES.inverted()
            for i in range(0, len(rows), 3)]


def pose(rig, skin):
    """Set the FK bones to one frame of skinning matrices."""
    joints = [rig.pose.bones[name] for name in JOINT_NAMES]
    rest = [b.bone.matrix_local for b in joints]
    parents = [JOINT_NAMES.index(b.parent.name) if b.parent.name != "Root" else -1 for b in joints]
    for j, bone in enumerate(joints):
        p = parents[j]
        relative = skin[p].inverted() @ skin[j] if p >= 0 else skin[j]
        basis = rest[j].inverted() @ relative @ rest[j]
        bone.rotation_mode = 'QUATERNION'
        bone.rotation_quaternion = basis.to_quaternion()
        bone.location = basis.translation
        bone.scale = (1., 1., 1.)


def stance(rig):
    """The crowd's idle frame as the still stance, with idle IK handles aligned."""
    bones = rig.pose.bones
    for _, suffix, _ in SIDES:
        for target in ("IK-Hand.", "IK-Foot."):
            bones[target + suffix]["IK"] = 0.0
    flat = list(rig["Crowd stance"])
    pose(rig, unpack([flat[i:i + 4] for i in range(0, len(flat), 4)]))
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


def face_offset(rig):
    """How far the face moved from the generated rest frame (Blender axes)."""
    return Vector(rig.get("Head offset", (0., 0., 0.)))

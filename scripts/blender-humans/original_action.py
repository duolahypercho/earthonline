"""Rehearse the baked walk, idle and seated poses on the editable rig.

Run on Rowan.blend with motion.json beside it. The file also includes a
planted hip hinge, the transition to sitting and a cylindrical grasp.
"""
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_pose import _place_knee, turn
from original_rig import JOINT_NAMES, _point

folder = Path(bpy.data.filepath).parent
motion = json.loads((folder / "motion.json").read_text())
scene = bpy.context.scene
body, = (o for o in scene.objects if o.type == "MESH" and o.find_armature())
rig = body.find_armature()
joints = [rig.pose.bones[name] for name in JOINT_NAMES]
rest = [b.bone.matrix_local.copy() for b in joints]
parents = [JOINT_NAMES.index(b.parent.name) if b.parent.name != "Root" else -1 for b in joints]
axes = Matrix.Rotation(math.pi / 2, 4, 'X')
to_native = axes.inverted()
for bone, pivot in zip(joints, motion["pivots"], strict=True):
    error = (bone.bone.head_local - _point(*pivot)).length
    assert error < 0.00001, (bone.name, "bind error mm", error * 1000)
    bone.rotation_mode = 'QUATERNION'
for key in rig.pose.bones:
    if "IK" in key:
        key["IK"] = 0.


def unpack(rows):
    def world(i):
        matrix = Matrix((*rows[i:i+3], (0, 0, 0, 1)))
        return axes @ matrix @ to_native
    return [world(i) for i in range(0, len(rows), 3)]


def posed(skin, j):
    return skin[j] @ rest[j].translation


def align(origin, target, rotation):
    m = rotation.to_matrix().to_4x4()
    m.translation = target - rotation @ origin
    return m


def joint(skin, j, rotation):
    skin[j] = align(rest[j].translation, posed_parent(skin, j), rotation)


def posed_parent(skin, j):
    return skin[parents[j]] @ rest[j].translation


def ease(t):
    t = min(1., max(0., t))
    return t*t*(3.-2.*t)


def key_pose(skin, frame):
    for j, bone in enumerate(joints):
        parent = parents[j]
        relative = skin[parent].inverted() @ skin[j] if parent >= 0 else skin[j]
        basis = rest[j].inverted() @ relative @ rest[j]
        rotation = basis.to_quaternion()
        if rotation.dot(bone.rotation_quaternion) < 0.:
            rotation.negate()
        bone.rotation_quaternion = rotation
        bone.location = basis.translation
        bone.keyframe_insert("rotation_quaternion", frame=frame, group=bone.name)
        if not bone.bone.use_connect:
            bone.keyframe_insert("location", frame=frame, group=bone.name)


def camera(frame, center, offset, lens=70):
    cam = scene.camera
    cam.location = center + Vector(offset)
    cam.rotation_euler = (center-cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    cam.keyframe_insert('location', frame=frame)
    cam.keyframe_insert('rotation_euler', frame=frame)
    cam.data.keyframe_insert('lens', frame=frame)


def matte(name, shade):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    m.diffuse_color = bsdf.inputs["Base Color"].default_value = (*shade, 1.)
    bsdf.inputs["Roughness"].default_value = 0.82
    return m


def prop(obj, name, bevel):
    obj.name = name
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    edge = obj.modifiers.new('Rounded edge', 'BEVEL')
    edge.width, edge.segments = bevel, 5
    obj.modifiers.new('Plane normals', 'WEIGHTED_NORMAL')
    obj.data.materials.append(matte(name, (0.08, 0.12, 0.14)))
    return obj


def visible(obj, start, stop):
    for f, hidden in ((1, True), (start, False), (stop+1, True)):
        obj.hide_render = obj.hide_viewport = hidden
        obj.keyframe_insert('hide_render', frame=f)
        obj.keyframe_insert('hide_viewport', frame=f)


scene.frame_start, scene.frame_end = 1, 216
scene.render.fps = 24
scene.objects["Studio floor"].scale.x = 8.
scene.render.resolution_x, scene.render.resolution_y = 720, 960
scene.render.resolution_percentage = 100
scene.cycles.samples = 6
scene.cycles.max_bounces = 3
scene.render.use_persistent_data = True
scene.render.filepath = "//action/take-"
scene.render.image_settings.file_format = "PNG"
for label, f in (("Walk", 1), ("Weight transfer", 55), ("Bend", 103),
                 ("Sit", 135), ("Grip", 177)):
    scene.timeline_markers.new(label, frame=f)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0., 0.397, 0.206))
bpy.context.object.dimensions = (0.55, 0.376, 0.412)
bench = prop(bpy.context.object, "Seat", 0.021)
visible(bench, 103, 176)
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.022, depth=0.156)
handle = prop(bpy.context.object, "Grip", 0.0025)
visible(handle, 177, 216)

# The walk advances in world space by one measured stride per cycle.
def sample(clip, phase):
    frames = motion[clip]
    n = len(frames) - int(clip == "idle")
    p = (phase % 1.) * n
    a, b = unpack(frames[int(p)]), unpack(frames[(int(p)+1) % n])
    return [m.lerp(other, p % 1.) for m, other in zip(a, b)]


plant = None
if "Crowd stance" in rig:
    # (--shared-skeleton) the crowd's walk floats and slides its stance
    # foot; hold each stance on the floor (original_plant).
    import original_plant
    plant = original_plant.Plant(body, joints, rest, motion, sample, _point)
    print("Planted the crowd walk: stride", round(plant.given, 4), "->", round(plant.stride, 4),
          "m, stances", [tuple(round(x, 3) for x in w) for w in plant.windows])
drops = []
for f in range(1, 55):
    cycle = (f - 1) / (24 * motion["seconds"][0])
    if plant:
        travel = plant.travel(cycle).translation
        skin = plant([Matrix.Translation(travel) @ m for m in sample("walk", cycle)], cycle)
        drops.append(plant.last_drop)
    else:
        travel = _point(0, 0, (cycle - 1.) * motion["stride"])
        skin = [Matrix.Translation(travel) @ m for m in sample("walk", cycle)]
    key_pose(skin, f)
    camera(f, travel + Vector((0., 0., 0.92)), (3.48, -1.97, 0.32))
if plant:
    print("Pelvis drop mm: max", round(max(drops) * 1000, 1), "mean", round(sum(drops) / len(drops) * 1000, 1))

for f in range(55, 103):
    skin = sample("idle", 0.21 + (f - 55) / (24 * motion["seconds"][1]))
    key_pose(skin, f)
    camera(f, Vector((0., 0., 0.92)), (0.6, -4.01, 0.27))

# Both feet are fixed for the entire hinge and descent. Re-solve each
# two-link leg after moving the pelvis, including the left/right stagger.
sit = [Matrix.Translation(_point(0., 0., -0.375)) @ m for m in unpack(motion["sit"])]
if plant:
    # The crowd's seated feet can point a shoe tip into the floor; set each
    # held foot down on it, as the walk's stances are.
    for side, (_, _, foot, toe) in enumerate(original_plant.FEET):
        low = plant.lowest(side, sit[foot], sit[toe])
        if low < original_plant.SOLE:
            up = Matrix.Translation((0., 0., original_plant.SOLE - low))
            sit[foot], sit[toe] = up @ sit[foot], up @ sit[toe]
            print("Seated", "LR"[side], "foot lifted mm", round((original_plant.SOLE - low) * 1000, 2))
idle = sample("idle", 0.75)
for f in range(103, 177):
    lower = ease((f-134)/30.)
    bend = ease((f-103)/15.) * (1-ease((f-119)/15.))
    forward = 0.55 * bend + 0.44 * math.sin(math.pi * lower)
    skin = [a.lerp(b, lower) for a, b in zip(idle, sit)]
    center = posed(skin, 0)
    center += _point(0., -0.08*bend, -0.068*bend + 0.081 * math.sin(math.pi * lower))
    skin[0] = align(rest[0].translation, center, turn(22*bend + 12*math.sin(math.pi*lower)) @ skin[0].to_quaternion())
    # The seated feet are farther apart than the idle feet. Lower the
    # pelvis into reach before solving either knee so both soles stay put.
    for leg in (47, 51):
        delta = posed_parent(skin, leg) - posed(sit, leg+2)
        reach = joints[leg].length + joints[leg+1].length - 0.0005
        limit = math.sqrt(reach**2 - delta.x**2 - delta.y**2)
        skin[0][2][3] -= max(0., delta.z - limit)
    for j, factor in ((1, 0.83), (2, 1.03), (3, 1.16), (4, 1.), (5, 0.75)):
        joint(skin, j, turn(math.degrees(factor*forward)) @ skin[j].to_quaternion())
    for j in (6, 7, 8):
        skin[j] = skin[5]
    for leg, arm in ((47, 10), (51, 29)):
        for j in (leg + 2, leg + 3):
            skin[j] = sit[j]
        hip, ankle = posed_parent(skin, leg), posed(skin, leg+2)
        knee = _place_knee(hip, ankle, joints[leg].length, joints[leg+1].length)
        for j, a, b in ((leg, hip, knee), (leg+1, knee, ankle)):
            axis = rest[j+1].translation - rest[j].translation
            skin[j] = align(rest[j].translation, a, axis.rotation_difference(b-a))
        for j in range(arm-1, arm+18):
            pitch = forward * (0.68 if j == arm-1 else -0.29)
            joint(skin, j, turn(math.degrees(pitch)) @ skin[j].to_quaternion())
    key_pose(skin, f)
    camera(f, Vector((0., 0.079, 0.92 - lower*0.22)), (-3.74, -1.58, 0.33))

# The handle stays still while the thumb comes around the opposite side.
skin = sample("idle", 0.25)
for j, rotation in ((10, turn(-9, -12, -34)), (11, turn(-71, 8, -43)),
                    (12, turn(-78, 12, -47))):
    joint(skin, j, rotation)
hand = skin[12] @ rest[12]
handle.matrix_world = hand @ Matrix.Translation((0., 0.082, 0.035)) @ Matrix.Rotation(math.pi/2, 4, 'Y')
angles = [(-22, -3, -3), (41, 52, 14), (52, 58, 14), (45, 55, 13), (26, 34, 13)]
OPPOSE = 72
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
DEEP = 0.0015   # m: hand skin may press this far into the handle (verify_action)


def grip(f, arcs, oppose):
    """The hand at frame f: each digit's segments flexed by its arc, the
    thumb swung across the palm by `oppose` degrees."""
    for digit, arc in enumerate(arcs):
        amount = ease((f-178-(4-digit)*0.9)/17.) * (1-ease((f-205)/12.))
        for segment, angle in enumerate(arc):
            j = 13 + digit*3 + segment
            flex = Quaternion((1,0,0), math.radians(angle * amount))
            if j == 13:
                axis = rest[j].to_quaternion().inverted() @ rest[12].to_3x3().col[1]
                flex = Quaternion(axis, math.radians(oppose * amount)) @ flex
            skin[j] = skin[parents[j]] @ rest[j] @ flex.to_matrix().to_4x4() @ rest[j].inverted()
    return skin


def clearance(arcs, oppose):
    """At the full grasp, on the deformed mesh: per hand bone, its skin's
    least clearance from the handle (negative inside) and the point."""
    key_pose(grip(200, arcs, oppose), 200)
    scene.frame_set(200)
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    co = np.empty((len(mesh.vertices), 3))
    mesh.vertices.foreach_get("co", co.ravel())
    inverse = handle.matrix_world.inverted()
    p = co @ np.array(inverse.to_3x3()).T + np.array(inverse.translation)
    out = {}
    for name, idx in skin_of.items():
        band = p[idx][np.abs(p[idx][:, 2]) < 0.076]
        if len(band):
            radius = np.linalg.norm(band[:, :2], axis=1)
            out[name] = (radius.min() - 0.022, band[radius.argmin()])
    return out


# Per hand bone, its skin: the distal pads as verify_action takes them (any
# weight), the palm and the other segments where the bone leads.
skin_of = {}
for g in body.vertex_groups:
    if g.name.startswith("LeftHand"):
        least = 0. if g.name[-1] == "3" else 0.5
        skin_of[g.name] = [v.index for v in body.data.vertices
                           if any(x.group == g.index and x.weight > least for x in v.groups)]
skin_of = {k: np.array(v) for k, v in skin_of.items() if v}
pad = ["LeftHand" + d + "3" for d in DIGITS]
arcs, oppose = [list(a) for a in angles], OPPOSE
gaps = clearance(arcs, oppose)
start = {k: v[0] for k, v in gaps.items()}
if max(abs(start[k]) for k in pad) > 0.0002 or min(start.values()) < -DEEP:
    # The handle offset and the arcs were set by hand on one hand. For
    # whatever hand this body has, wrap it again: open the fingers and seat
    # the handle against the palm and the finger roots, close each finger a
    # segment at a time until that segment meets the handle, then swing the
    # thumb across until its pad does.
    for arc in arcs[1:]:
        arc[:] = [0., 0., 0.]
    seat = ["LeftHand"] + ["LeftHand" + d + "1" for d in DIGITS[1:]]
    moved = Vector()
    for _ in range(12):
        gaps = clearance(arcs, oppose)
        name = min(seat, key=lambda k: gaps[k][0])
        gap, (x, y, _) = gaps[name]
        if abs(gap) < 0.00005:
            break
        step = handle.matrix_world.to_3x3() @ Vector((x, y, 0.)).normalized() * gap
        handle.matrix_world = Matrix.Translation(step) @ handle.matrix_world
        moved += step
    for segment in range(3):
        # A pressing fingertip may bend back a little at its last joint.
        low, high = np.full(4, -10. if segment == 2 else 0.), np.full(4, 115.)
        for _ in range(16):
            mid = 0.5 * (low + high)
            for d in range(4):
                arcs[d + 1][segment] = mid[d]
            gaps = clearance(arcs, oppose)
            touch = np.array([gaps["LeftHand" + DIGITS[d + 1] + str(segment + 1)][0] for d in range(4)])
            low = np.where(touch > 0, mid, low)      # clear: close further
            high = np.where(touch > 0, high, mid)    # inside: open
        for d in range(4):
            arcs[d + 1][segment] = 0.5 * (low[d] + high[d])
    # The thumb keeps its swing; its root opens away from the palm (more
    # negative) until the pad rests on the handle. Over this range the pad
    # only comes nearer the handle as the root closes.
    def thumb(base):
        arcs[0][0] = base
        return clearance(arcs, oppose)[pad[0]][0]
    low, high = -100., float(angles[0][0])
    assert thumb(low) > 0 >= thumb(high), ("the thumb pad cannot be set on the handle", thumb(low), thumb(high))
    for _ in range(16):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if thumb(mid) > 0 else (low, mid)
    arcs[0][0] = 0.5 * (low + high)
    gaps = clearance(arcs, oppose)
    end = {k: v[0] for k, v in gaps.items()}
    short = lambda d: {k.replace("LeftHand", "") or "Palm": round(float(v) * 1000, 2) for k, v in sorted(d.items())}
    print("Fitted grasp: handle moved mm", round(moved.length * 1000, 2), "arcs deg",
          dict(zip(DIGITS, ([round(float(a), 1) for a in arc] for arc in arcs))))
    print("Fitted grasp clearance mm", short(start), "->", short(end))
    assert max(abs(end[k]) for k in pad) < 0.0005, ("a pad misses the handle", short(end))
    assert min(end.values()) > -DEEP, ("hand skin inside the handle", short(end))
for f in range(177, 217):
    key_pose(grip(f, arcs, oppose), f)
    camera(f, handle.location, (0.29, -0.338, 0.167), 76)

# Eye darts precede the weight transfer. Keep both eyelids slightly out of phase.
shapes = body.data.shape_keys.key_blocks
for name, values in (
    ("Blink.L", [(1,0), (30,0), (32,1), (35,0), (74,0), (76,1), (80,0), (143,0), (145,1), (148,0)]),
    ("Blink.R", [(1,0), (30,0), (32,0.94), (35,0), (74,0), (76,0.97), (79,0), (143,0), (145,1), (149,0)]),
    ("Gaze horizontal", [(1,0), (58,0), (61,0.53), (75,0.34), (79,-0.08), (102,0)]),
    ("Gaze vertical", [(1,0), (99,0), (115,-0.48), (133,0), (146,-0.34), (169,0)]),
    ("Chest", [(1,0), (52,0), (75,0.065), (101,0), (140,0.04), (164,0)]),
):
    for f, val in values:
        shapes[name].value = val
        shapes[name].keyframe_insert("value", frame=f)
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(folder / "Rowan-action.blend"))
print("Checked 55 native bind pivots and keyed", scene.frame_end, "frames")

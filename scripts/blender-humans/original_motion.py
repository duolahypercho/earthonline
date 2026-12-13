"""A short, loopable facial performance on the exported character."""
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_pose import relax, turn

scene = bpy.context.scene
out = Path(bpy.data.filepath).parent
frames = out / 'frames'
frames.mkdir(exist_ok=True)
body = next((o for o in scene.objects if o.type == 'MESH' and o.find_armature()))
rig = body.find_armature()
relax(rig)
pb = rig.pose.bones
keys = body.data.shape_keys.key_blocks
scene.render.fps = 24
scene.frame_start = 1
scene.frame_end = 96
scene.render.resolution_x = 720
scene.render.resolution_y = 816
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.render.threads_mode = 'FIXED'
scene.render.threads = 10
scene.render.filepath = str(frames / 'take-')
scene.render.image_settings.file_format = 'PNG'
scene.cycles.samples = 6
scene.cycles.max_bounces = 3
scene.cycles.use_adaptive_sampling = True
cam = scene.camera
cam.location = (-0.21, -1.21, 1.684)
cam.rotation_euler = (Vector((0.035, -0.015, 1.6)) - cam.location).to_track_quat('-Z', 'Y').to_euler()


def setkeys(name, *items):
    key = keys[name]
    for tick, value in items:
        key.value = value
        key.keyframe_insert(data_path='value', frame=tick)


# Stagger the two eyelids and let one mouth corner lead the other.
for side in ['L', 'R']:
    bias = 0 if side == 'R' else 0.16
    lag = 0 if side == 'L' else 2.0
    setkeys('Blink.' + side, (1, 0.0), (12 + bias, 0), (14 + bias, 1), (15 + bias, 0.81), (18.5 + bias, 0.02), (67 + bias, 0), (68.8 + bias, 0.99), (70 + bias, 0.74), (74 + bias, 0), (97, 0))
    k = 1 if side == 'L' else 0.73
    setkeys('Brow lift.' + side, (1, 0.01), (15, 0.01), (24, 0.39 * k), (38, 0.22 * k), (56, 0.07), (70, -0.1), (79, 0.09), (97, 0.01))
    setkeys('Smile.' + side, (1, 0.05), (21 + lag, 0.045), (36 + lag, 0.67 * k), (47 + lag, 0.81 * k), (59 + lag, 0.64 * k), (73 + lag, 0.21), (91, 0.07), (97, 0.05))
    setkeys('Inner brow.' + side, (1, 0), (11, 0), (20 - lag, 0.23 * k), (32, -0.06), (52, -0.08), (66, 0.04), (97, 0))
    setkeys('Outer brow.' + side, (1, 0), (14, 0), (25 - lag, 0.26 * (1.4 - k)), (43, 0.12), (65, -0.04), (97, 0))
    setkeys('Cheek lift.' + side, (1, 0), (23 + lag, 0.01), (37 + lag, 0.43 * k), (50 + lag, 0.58 * k), (62 + lag, 0.45 * k), (76, 0.12), (97, 0))
    setkeys('Squint.' + side, (1, 0.04), (13, 0), (20, 0), (39 + lag, 0.32 * k), (53 + lag, 0.43 * k), (64, 0.22 * k), (68, 0), (78, 0.14), (97, 0.04))
    setkeys('Nostril flare.' + side, (1, 0.04), (23, 0.13), (40, 0.28 * k), (63, 0.09), (79, 0.15), (97, 0.04))
    setkeys('Dimple.' + side, (1, 0), (27, 0.03), (46, 0.45 * k), (58, 0.36 * k), (72, 0.07), (97, 0))
setkeys('Lip press', (1, 0.08), (15, 0), (62, 0), (74, 0.45), (87, 0.14), (97, 0.08))
setkeys('Jaw shift', (1, 0), (18, -0.08), (30, 0.04), (49, 0.17), (65, 0.05), (87, -0.02), (97, 0))
setkeys('Brow angle.L', (1, -0.08), (15, -0.16), (28, 0.23), (48, 0.075), (65, -0.045), (97, -0.08))
# Two quick shifts of focus lead the larger head turns. Brief corrections
# keep the gaze on the same target through the nod and the recovery.
setkeys('Gaze horizontal', (1, 0.12), (8, 0.15), (10, -0.66), (16, -0.59),
        (24, -0.21), (32, -0.19), (33, -0.12), (44, -0.17), (46, -0.29),
        (52, -0.26), (54, -0.19), (64, -0.20), (66, 0.57), (74, 0.40),
        (83, 0.13), (89, 0.10), (97, 0.12))
setkeys('Gaze vertical', (1, -0.19), (8, -0.21), (10, 0.12), (16, 0.12),
        (24, 0.03), (32, 0.05), (34, 0.09), (40, 0.16), (46, 0.06),
        (53, 0.03), (65, 0.07), (67, -0.19), (86, -0.26), (97, -0.19))
setkeys('Mouth shift', (1, 0.02), (20, 0.01), (29, 0.14), (52, 0.06),
        (74, -0.05), (97, 0.02))
setkeys('Cheek fullness', (1, 0), (23, 0.015), (40, 0.14), (56, 0.13), (81, 0.02), (97, 0))
setkeys('Jaw open', (1, 0), (16, 0), (21, 0.31), (30, 0.1), (43, 0.15), (48, 0.12), (67, 0), (97, 0))
setkeys('Chest', (1, 0), (29, 0.074), (66, -0.018), (97, 0))
setkeys('Hair sweep', (1, 0), (14, 0), (22, 0.035), (30, -0.024), (37, 0.012), (53, 0), (69, -0.02), (80, 0.02), (97, 0))

def track(name, samples):
    bone = pb[name]
    base = bone.rotation_quaternion.copy()
    basis = bone.bone.matrix_local.to_quaternion()
    for tick, pitch, yaw, roll in samples:
        bone.rotation_quaternion = base @ basis.inverted() @ turn(pitch, yaw, roll) @ basis
        bone.keyframe_insert(data_path="rotation_quaternion", frame=tick)


# The head initiates the turn. The thorax trails it, then settles during
# the exhale. All tracks have identical first and wrap keys.
track("Head", [
    (1, 2.4, 11.5, -1.5), (10, 2.7, 11.9, -1.4), (15, 0.4, 4.3, -0.4),
    (22, -1.5, -5.8, 1.3), (27, -0.7, -4.7, 1.1), (34, -0.6, -4.4, 0.8),
    (39, 1.4, -4.1, 0.5), (45, -0.9, -4.3, 1.0), (51, -0.6, -4.5, 1.3),
    (62, 0.8, -3.6, 0.6), (67, 1.7, -1, -0.7), (76, 2.9, 9.2, -1.9),
    (83, 2.3, 12.4, -1.7), (90, 2.3, 11.3, -1.5), (97, 2.4, 11.5, -1.5),
])
track("Neck", [
    (1, 0.6, 4.7, -0.2), (12, 0.9, 5.1, -0.4), (20, 0.3, -0.5, 0.6),
    (27, -0.3, -1.8, 0.7), (35, -0.2, -1.3, 0.5), (41, 0.7, -1.4, 0.2),
    (48, -0.4, -1.4, 0.4), (65, 0.4, -1.0, 0.4), (73, 1.1, 1.9, -0.4),
    (84, 0.7, 5.3, -0.5), (97, 0.6, 4.7, -0.2),
])
track("Spine2", [
    (1, 0, 1.7, 0), (15, -0.4, 1.9, -0.2), (30, -0.8, -1.1, 0.6),
    (43, -0.25, -1.7, 0.5), (68, 0.55, -1.0, 0.2), (85, 0.22, 1.5, -0.2),
    (97, 0, 1.7, 0),
])
for side, sign, lag in (("Left", 1, 0), ("Right", -1, 2)):
    track(side + "Shoulder", [
        (1, 0, 0, 0), (14 + lag, 0, 0, 0.34 * sign),
        (29 + lag, 0, -0.51 * sign, 1.35 * sign),
        (53 + lag, 0, -0.22 * sign, 0.48 * sign),
        (74 + lag, 0, 0.38 * sign, -0.36 * sign), (97, 0, 0, 0),
    ])
    track(side + "Arm", [
        (1, 0, 0, 0), (18 + lag, -0.7 * sign, 0, -0.35 * sign),
        (34 + lag, 1.5 * sign, 0, -1.12 * sign),
        (62 + lag, 0.3 * sign, 0, 0), (79 + lag, -0.57 * sign, 0, 0.36 * sign),
        (97, 0, 0, 0),
    ])

scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'Rowan-motion.blend'))

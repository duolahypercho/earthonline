"""Verify motion on the actual skinned vertices and the exported game pivots."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_rig import JOINT_NAMES, _point

scene = bpy.context.scene
body, = (o for o in scene.objects if o.type == 'MESH' and o.find_armature())
rig = body.find_armature()
bones = rig.pose.bones
motion = json.loads((Path(bpy.data.filepath).parent / "motion.json").read_text())
assert scene.frame_start == 1 and scene.frame_end == 216
for name, pivot in zip(JOINT_NAMES, motion['pivots'], strict=True):
    assert (bones[name].bone.head_local - _point(*pivot)).length < 1e-5, name


def geometry():
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    coords = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", coords.ravel())
    assert np.isfinite(coords).all()
    return coords


def weights(prefix):
    return np.array([v.index for v in body.data.vertices if any(
        g.weight > 0 and body.vertex_groups[g.group].name.startswith(prefix)
        for g in v.groups)])


# Ankle weights extend into the calf, and the toe box has its own joint.
# Follow the entire original shoe, including the flexible forefoot.
source, _ = json.loads((Path(bpy.data.filepath).parent / "source.json").read_text())
feet = [np.array([i for i, (p, _, part, *rest) in enumerate(source)
                  if part == "shoes" and sign*p[0] > 0]) for sign in (1, -1)]
assert all(len(foot) > 0 for foot in feet)
assert sum(map(len, feet)) == sum(v[2] == "shoes" for v in source)
if "Crowd bind" in rig:
    # (--shared-skeleton) the cook's maps carried the shoes onto the crowd bind.
    import original_refit
    refit = original_refit.load(Path(bpy.data.filepath).parent)[0]

    def rest(i):
        p, (a, b, t), *_ = source[i]
        t = 0. if a == b or t <= 0 else min(t, 1.)
        pairs = [(np.array([a]), np.array([1. - t])), (np.array([b]), np.array([t]))]
        return _point(*original_refit.carry(refit, np.array([p], float), pairs)[0])
else:
    def rest(i):
        return _point(*source[i][0])
assert all((body.data.vertices[i].co-rest(i)).length < 1e-5
           for i in np.concatenate(feet))
lowest, steps, planted = [], {}, []
for frame in range(1, 217):
    scene.frame_set(frame)
    xyz = geometry()
    lowest.append(xyz[:, 2].min())
    if frame <= 54:
        for side, indices in enumerate(feet):
            phase = (frame-1)/(24*motion['seconds'][0]) + 0.5*side
            if 0.13 < phase % 1 < 0.36:
                # Compare the same foot and same stance in world space.
                steps.setdefault((side, int(phase)), []).append(xyz[indices])
    if 103 <= frame <= 176:
        planted.append(xyz[np.concatenate(feet)])
    for side in ('Left', 'Right'):
        for a, b in (('Arm','ForeArm'), ('ForeArm','Hand'), ('UpLeg','Leg'), ('Leg','Foot')):
            gap = (bones[side+a].tail-bones[side+b].head).length
            assert gap < 1e-5, (frame, side, a, gap)


def drift(points):
    assert len(points) > 2
    return np.linalg.norm(np.array(points)-points[0], axis=2).max()


# Every stance the 54 walk frames hold completely: both feet, three or more
# (four with the generated walk; the crowd's longer cycle cuts off the last).
complete = {k: v for k, v in steps.items() if len(v) > 2}
assert all(sum(side == s for s, _ in complete) >= 1 for side in (0, 1)) and len(complete) >= 3, sorted(steps)
walk = max(map(drift, complete.values()))
static = drift(planted)
print("Checked 216 frames, lowest vertex mm", min(lowest)*1000, "loaded foot drift mm", walk*1000,
      "planted hinge and seat drift mm", static*1000)
# Measure everything, then fail on all that is out of bounds.
failed = []
if min(lowest) <= -0.001:
    failed.append("A shoe crosses the ground")
if not (walk < 0.001 and static < 0.0001):
    failed.append("A planted shoe slides")
scene.frame_set(200)
grip = scene.objects["Grip"].matrix_world.inverted()
p = geometry() @ np.array(grip.to_3x3()).T + np.array(grip.translation)
for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
    v = p[weights("LeftHand"+digit+"3")]
    band = v[np.abs(v[:, 2]) < 0.076]
    clearance = np.linalg.norm(band[:, :2], axis=1).min() - 0.022
    print("Distal pad to grip mm", digit, round(clearance*1000, 3))
    if abs(clearance) >= 0.001:
        failed.append(f"{digit} pad off the grip by {clearance*1000:.1f} mm")
# The rest of the hand may press into the handle, not pass through it.
for g in body.vertex_groups:
    if g.name.startswith("LeftHand"):
        v = p[[x.index for x in body.data.vertices if any(y.group == g.index and y.weight > 0.5 for y in x.groups)]]
        band = v[np.abs(v[:, 2]) < 0.076]
        if len(band):
            depth = 0.022 - np.linalg.norm(band[:, :2], axis=1).min()
            if depth >= 0.0015:
                failed.append(f"{g.name} skin {depth*1000:.1f} mm inside the grip")
assert not failed, failed
print("PASS")

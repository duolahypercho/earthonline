"""Check the performance in Rowan-motion.blend without rendering or saving."""
import bpy
import numpy as np
from mathutils import Quaternion

scene = bpy.context.scene
(body,) = [o for o in scene.objects if o.type == 'MESH' and o.find_armature()]
rig = body.find_armature()
bones = rig.pose.bones
keys = body.data.shape_keys.key_blocks
assert scene.frame_start == 1 and scene.frame_end == 96 and (scene.render.fps == 24)
sides = ('Left', 'Right')
digits = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')

def vertices():
    bpy.context.view_layer.update()
    geom = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    a = np.empty((len(geom.vertices), 3), dtype=np.float32)
    geom.vertices.foreach_get('co', a.ravel())
    assert np.isfinite(a).all()
    return a

def distance(a, b):
    return np.linalg.norm(a - b, axis=-1)
(frames, morphs, gaps, elbows, ankles, displacement) = ([], [], [], [], [], [])
for f in range(1, 98):
    scene.frame_set(f)
    frames.append(np.array([np.array(b.matrix) for b in bones]))
    morphs.append([k.value for k in keys])
    elbows.append([list(bones[side + 'ForeArm'].head) for side in sides])
    ankles.append([list(bones[side + 'Foot'].head) for side in sides])
    for side in sides:
        for (a, b) in [('Arm', 'ForeArm'), ('ForeArm', 'Hand')]:
            gaps.append((bones[side + a].tail - bones[side + b].head).length)
    points = vertices()
    if f == 1:
        first = points.copy()
        soles = first[:, 2] < 0.015
        assert np.count_nonzero(soles) > 0
    displacement.append(distance(first[soles], points[soles]).max())
(frames, morphs, gaps, elbows, ankles) = map(np.array, (frames, morphs, gaps, elbows, ankles))
assert np.isfinite(frames).all() and np.isfinite(morphs).all()
wrap = distance(first, points).max()
active = np.count_nonzero(np.ptp(morphs, axis=0) > 0.001)
span = np.linalg.norm(np.ptp(elbows, axis=0), axis=-1)
steps = distance(elbows[1:], elbows[:-1])
assert np.isfinite(elbows).all()
print('Evaluated', len(first), 'vertices,', len(frames) - 1, 'frames plus wrap frame,', active, 'active morphs')
print('Loop pose matrix max delta', np.abs(frames[0] - frames[-1]).max(), 'morph max delta', np.abs(morphs[0] - morphs[-1]).max(), 'mesh max delta mm', wrap * 1000)
print('Arm-forearm and forearm-wrist maximum gap mm', gaps.max() * 1000, 'largest elbow step mm', steps.max() * 1000, 'elbow excursion envelope mm', span * 1000)
print('Planted feet: maximum drift over', np.count_nonzero(soles), 'sole vertices mm', max(displacement) * 1000, 'ankle drift mm', distance(ankles, ankles[0]).max() * 1000, 'ground clearance mm', first[:, 2].min() * 1000)
for side in sides:
    blink_key = keys.find('Blink.' + side[0])
    assert blink_key > 0
    blink = morphs[:-1, blink_key]
    print(side, 'maximum eyelid closure', blink.max(), 'blink episodes', np.sum((blink[:-1] < 0.9) & (blink[1:] >= 0.9)))
    assert np.sum((blink[:-1] < 0.9) & (blink[1:] >= 0.9)) == 2

# Fingertips may inherit their parent rotations, but other fingers must stay still.
scene.frame_set(1)
baseline = vertices()
by_group = {g.index: g.name for g in body.vertex_groups}
weights = {name: [] for name in by_group.values()}
for v in body.data.vertices:
    for g in v.groups:
        if g.weight > 0:
            weights[by_group[g.group]].append(v.index)
(movement, leak, return_error) = ([], [], [])
for side in sides:
    for digit in digits:
        chain = side + 'Hand' + digit
        for j in (1, 2, 3):
            name = chain + str(j)
            b = bones[name]
            q = b.rotation_quaternion.copy()
            b.rotation_quaternion = q @ Quaternion((1, 0, 0), 0.32)
            change = distance(vertices(), baseline)
            allowed = np.zeros(len(first), dtype=bool)
            for index in range(j, 4):
                allowed[weights[chain + str(index)]] = True
            movement.append(change[allowed].max())
            leak.append(change[~allowed].max())
            b.rotation_quaternion = q
            return_error.append(distance(vertices(), baseline).max())
print('Finger rotations', len(movement), 'minimum of peak responses mm', min(movement) * 1000, 'maximum movement outside target chain mm', max(leak) * 1000, 'maximum reset drift mm', max(return_error) * 1000)
assert len(movement) == 30 and min(movement) > 0.002 and (max(leak) < 1e-05) and (max(return_error) < 1e-05)
assert wrap < 1e-05 and np.abs(frames[0] - frames[-1]).max() < 1e-05 and (np.abs(morphs[0] - morphs[-1]).max() < 1e-05)
assert active >= 20 and steps.max() < 0.01 and (gaps.max() < 0.0001) and (min(span) > 0.001)
assert distance(ankles, ankles[0]).max() < 1e-05 and max(displacement) < 1e-05 and (first[:, 2].min() > -0.0005)
print('PASS')

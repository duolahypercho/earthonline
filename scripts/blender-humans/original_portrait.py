"""Three-quarter portrait with a large softbox and two narrower lights."""
import sys
import bpy
from mathutils import Vector
from pathlib import Path
folder = Path(bpy.data.filepath).parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_pose import relax, turn

scene = bpy.context.scene
(body,) = [o for o in scene.objects if o.type == 'MESH' and o.find_armature()]
rig = body.find_armature()
relax(rig)

def rotate(name, pitch, yaw, roll):
    bone = rig.pose.bones[name]
    q = bone.bone.matrix_local.to_quaternion()
    bone.rotation_quaternion = bone.rotation_quaternion @ q.inverted() @ turn(pitch, yaw, roll) @ q
rotate('Head', 2.2, 3.2, -3.1)
rotate('Neck', -0.2, 1.5, 1.5)
k = body.data.shape_keys.key_blocks
expression = {
    'Gaze horizontal': -0.51,
    'Gaze vertical': 0.025,
    'Jaw width': 0.12,
    'Chin length': -0.12,
    'Mouth width': 0.32,
    'Lip press': 0.015,
    'Mouth shift': 0.13,
    'Smile.L': 0.28,
    'Smile.R': 0.16,
    'Dimple.L': 0.16,
    'Upper lip': 0.15,
    'Lower lip': 0.10,
    'Inner brow.R': -0.35,
    'Inner brow.L': -0.31,
    'Outer brow.L': 0.14,
    'Squint.R': 0.09,
    'Squint.L': 0.13,
    'Brow weight': 0.49,
    'Cheek lift.L': 0.18,
    'Nose width': 0.2,
    'Nose bridge': 0.24,
    'Hair sweep': -0.17
}
for (name, x) in expression.items():
    k[name].value = x
bpy.context.view_layer.update()
aim = Vector((0.056, -0.055, 1.639))

def point_at(obj, location):
    obj.rotation_euler = (location - obj.location).to_track_quat('-Z', 'Y').to_euler()
cam = scene.camera
cam.location = (-0.422, -1.045, 1.693)
cam.data.lens = 87
point_at(cam, aim)
cam.data.dof.use_dof = True
eye = rig.pose.bones['RightEye'].tail
cam.data.dof.focus_distance = abs((eye - cam.location).dot((aim - cam.location).normalized()))
cam.data.dof.aperture_fstop = 3.6
cam.data.dof.aperture_blades = 9
scene.world.node_tree.nodes['Background'].inputs[0].default_value = (0.05, 0.065, 0.092, 1)
for ob in list(scene.objects):
    if ob.type == 'LIGHT':
        bpy.data.objects.remove(ob, do_unlink=True)

def emit(name, loc, tint, energy, width, height):
    lamp = bpy.data.lights.new(name, 'AREA')
    lamp.shape = 'RECTANGLE'
    lamp.size = width
    lamp.size_y = height
    lamp.energy = energy
    lamp.color = tint
    ob = bpy.data.objects.new(name, lamp)
    scene.collection.objects.link(ob)
    ob.location = loc
    point_at(ob, aim)
emit('Window', (0.96, -1.46, 2.45), (1, 0.87, 0.71), 58, 0.87, 1.44)
emit('Return', (-1.65, -1.12, 1.86), (0.52, 0.65, 0.94), 19, 1.65, 1.65)
emit('Edge', (-0.72, 0.63, 1.98), (0.73, 0.86, 1.0), 13, 0.52, 1.13)
emit('Catchlight', (-0.22, -1.7, 1.78), (1, 0.9, 0.76), 3, 0.14, 0.1)
scene.render.filepath = '//three-quarter.png'
scene.render.resolution_x = 1092
scene.render.resolution_y = 1365
scene.render.threads = 5
scene.cycles.samples = 24
scene.cycles.max_bounces = 4
scene.view_settings.look = 'AgX - Medium High Contrast'
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(folder / 'Rowan-portrait.blend'))
bpy.ops.render.render(write_still=True)

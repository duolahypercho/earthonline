"""Turn the fitted character in place in the same lighting for a full revolution."""
from math import tau
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_pose import relax

folder = Path(bpy.data.filepath).parent
scene = bpy.context.scene
rig, = (o for o in scene.objects if o.type == 'ARMATURE')
relax(rig)
scene.frame_start, scene.frame_end = 1, 96
scene.render.fps = 24
scene.render.resolution_x, scene.render.resolution_y = 720, 1024
scene.render.resolution_percentage = 100
scene.render.filepath = "//turn/angle-"
scene.render.image_settings.file_format = "PNG"
scene.cycles.samples = 7
scene.cycles.max_bounces = 3
cam = scene.camera
cam.location = (0., -4.45, 1.14)
cam.rotation_euler = (Vector((0., 0., 0.925)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = 76

# Use a constant angular velocity. The final key is a duplicate for
# playback across the loop and sits outside the rendered range.
rig.rotation_mode = 'XYZ'
for frame in range(1, scene.frame_end + 2):
    rig.rotation_euler.z = tau * (frame - 1) / scene.frame_end
    rig.keyframe_insert(data_path="rotation_euler", index=2, frame=frame)
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(folder / "Rowan-turntable.blend"))

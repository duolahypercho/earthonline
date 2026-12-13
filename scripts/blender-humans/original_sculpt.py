"""Inspect the evaluated mesh in flat grey. All distances and view widths are metres."""
from math import cos, radians, sin
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_pose import relax


def setup(scene):
    scene.use_nodes = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.engine = 'CYCLES'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8
    scene.cycles.samples = 24
    scene.cycles.max_bounces = 1
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.render.film_transparent = False
    for ob in scene.objects:
        if ob.type == 'LIGHT' or ob.name == 'Studio floor':
            ob.hide_render = True
    grey = bpy.data.materials.new('Neutral clay')
    grey.use_nodes = True
    graph = grey.node_tree
    graph.nodes.clear()
    diffuse = graph.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value = (0.48, 0.48, 0.48, 1)
    graph.links.new(diffuse.outputs[0], graph.nodes.new('ShaderNodeOutputMaterial').inputs[0])
    scene.view_layers[0].material_override = grey
    sky = bpy.data.worlds.new("Neutral ambient")
    sky.use_nodes = True
    sky.node_tree.nodes["Background"].inputs[0].default_value = (0.155, 0.155, 0.155, 1)
    scene.world = sky
    key = bpy.data.lights.new("Diffuse inspection", "AREA")
    key.shape, key.size, key.energy = 'DISK', 3.6, 163
    lamp = bpy.data.objects.new(key.name, key)
    scene.collection.objects.link(lamp)
    cam = bpy.data.objects.new('Measurement', bpy.data.cameras.new('Measurement'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = 'ORTHO'
    return lamp, cam


def render(scene, equipment, path, center, angle, span, pixels, pitch=0):
    lamp, cam = equipment
    center = Vector(center)
    az, el = radians(angle), radians(pitch)
    ray = Vector((sin(az)*cos(el), -cos(az)*cos(el), sin(el)))
    cam.location = center + 4 * ray
    cam.rotation_euler = (-ray).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale = span
    lamp.location = center + 2.8 * ray + Vector((-1.95*cos(az), -1.95*sin(az), 2.45))
    lamp.rotation_euler = (center-lamp.location).to_track_quat('-Z','Y').to_euler()
    scene.render.resolution_x, scene.render.resolution_y = pixels
    scene.render.filepath = str(path.with_suffix('.png'))
    bpy.ops.render.render(write_still=True)


def inspect():
    args = sys.argv[sys.argv.index('--')+1:]
    out = Path(args[0]).resolve()
    out.mkdir(exist_ok=True, parents=True)
    scene = bpy.context.scene
    rig, = (o for o in scene.objects if o.type == 'ARMATURE')
    camera = scene.camera
    lights = setup(scene)
    if '--take' in args:
        scene.camera = camera
        lamp = lights[0]
        center = Vector((0, 0, 1.0))
        lamp.location = center + Vector((-1.95, -2.8, 2.45))
        lamp.rotation_euler = (center-lamp.location).to_track_quat('-Z','Y').to_euler()
        scene.objects['Studio floor'].hide_render = False
        scene.render.filepath = str(out / 'take-')
        scene.render.resolution_percentage = 75
        scene.cycles.samples = 8
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(out / 'Rowan-clay.blend'))
        return
    if '--poses' in args:
        for frame, name in ((7,'walk'), (70,'shift'), (118,'hinge'), (165,'sit'), (200,'grip')):
            scene.frame_set(frame)
            mid = rig.pose.bones['Hips'].head.copy()
            mid.x, mid.z = 0, 0.9
            if name == 'grip':
                mid = scene.objects['Grip'].matrix_world.translation
            for i, a in enumerate((42, -115) if name == 'grip' else (27, -82, 154)):
                span, size = (0.25, (576,576)) if name == 'grip' else (1.9, (448,760))
                render(scene, lights, out / f'{name}-{i}', mid, a, span, size, 9 if name == 'grip' else 0)
        return
    if '--bind' in args:
        rig.data.pose_position = 'REST'
    else:
        relax(rig)
    bpy.context.view_layer.update()
    eyes = sum((rig.pose.bones[s+'Eye'].head for s in ('Left', 'Right')), Vector()) / 2
    width = 960 if '--bind' in args else 576
    for a in (0, 45, 90, 180):
        render(scene, lights, out / f'body-{a:03}', (0, 0, 0.91), a, 1.92, (width,1152))
    if '--bind' in args:
        return
    for a in (0, -38, 90, 165):
        render(scene, lights, out / f'face-{a:03}', eyes + Vector((0,0.065,-0.008)), a, 0.36, (720,864))


if __name__ == '__main__':
    inspect()

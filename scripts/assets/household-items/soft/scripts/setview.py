"""the four items together, from the exported GLBs (re-import), same lights as render.py. setview.py OUTDIR"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
out = args()[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = cpu(48)
def item(name, loc=(0, 0, 0), yaw=0, tilt=0):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{OUT}/{name}/{name}.glb')
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None: o.location = loc; o.rotation_mode = 'XYZ'; o.rotation_euler = (math.radians(tilt), 0, math.radians(yaw))
    return new
item('couch_three_seat_worn'); item('throw_blanket_dark_fringed')
item('cushion_loose_faded_print', (0.66, -0.02, 0.445), 14, -6)
item('cushion_loose_green', (0.28, 0.03, 0.40), -17, -10)
def mat(name, col):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = .7; return m
bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(mat('floor', (.32, .30, .27)))
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 3.2, 0), rotation=(math.radians(90), 0, 0)); wall = bpy.context.object; wall.data.materials.append(mat('wall', (.6, .58, .54)))
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.75, .85, 1, 1); bg.inputs[1].default_value = .35
def area(loc, size, watts, at):
    l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = watts; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
area((-3.2, -2.2, 2.2), 1.6, 160, (0, 0, .4)); area((1.5, 2.4, 2.0), 1.2, 60, (0, 0, .4))
c = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam; c.clip_start = .02
for name, loc, at, mm in (('set_front', (1.0, -2.5, 1.55), (0, 0, .42), 35), ('set_rear', (-1.7, 2.3, 1.35), (-.2, .1, .45), 35),
                          ('set_cushions', (0.75, -1.05, 1.05), (.42, 0, .55), 40), ('set_throw', (-0.55, 0.98, 0.78), (-.5, .46, .50), 35)):
    cam.location = loc; c.lens = mm; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); S.render.filepath = f'{out}/{name}.png'; bpy.ops.render.render(write_still=True)

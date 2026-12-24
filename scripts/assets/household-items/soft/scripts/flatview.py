"""curtains, rod and rug from the exported GLBs: the pair over a 3.90 m window, the rug on the floor."""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
out = args()[0]
bpy.ops.wm.read_factory_settings(use_empty=True)
S = cpu(48)
def item(name, loc):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f'{OUT}/{name}/{name}.glb')
    for o in set(bpy.data.objects) - before:
        if o.parent is None: o.location = loc
import json
rc = json.load(open(f'{OUT}/curtain_faded_drawn/curtain_faded_drawn.meta.json'))['rod']['rod_origin_above_origin_m']
item('curtain_faded_gathered', (-1.82, 0, 0.40)); item('curtain_faded_drawn', (1.555, 0, 0.40)); item('curtain_rod_long', (0, 0.0, 0.40 + rc)); item('rug_worn_bordered', (0, -2.2, 0))
def mat(name, col):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = .8; return m
bpy.ops.mesh.primitive_plane_add(size=14); bpy.context.object.data.materials.append(mat('floor', (.22, .16, .10)))
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.12, 1.55), rotation=(math.radians(90), 0, 0)); w_ = bpy.context.object; w_.scale = (3.9, 2.0, 1); w_.data.materials.append(mat('pane', (.55, .62, .7)))
for x in (-3.0, 3.0):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(x, 0.12, 1.4), rotation=(math.radians(90), 0, 0)); o = bpy.context.object; o.scale = (2.1, 2.8, 1); o.data.materials.append(mat('wall', (.6, .58, .54)))
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.75, .85, 1, 1); bg.inputs[1].default_value = .4
def area(loc, size, watts, at):
    l = bpy.data.lights.new('a', 'AREA'); l.size = size; l.energy = watts; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
area((-3.2, -2.6, 2.6), 1.6, 180, (0, 0, 1)); area((3.0, -3.0, 1.8), 2.0, 50, (0, 0, 1))
c = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam; c.clip_start = .02
for name, loc, at, mm in (('curtains', (0.4, -5.0, 1.6), (0, 0, 1.35), 40), ('curtain_near', (0.55, -1.35, 1.75), (1.5, 0, 1.45), 35), ('rug', (1.6, -3.9, 1.6), (0, -2.2, 0), 35), ('rug_near', (0.95, -3.2, 0.5), (0.65, -2.75, 0), 35)):
    cam.location = loc; c.lens = mm; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); S.render.filepath = f'{out}/{name}.png'; bpy.ops.render.render(write_still=True)

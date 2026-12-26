import bpy, os, sys, math, colorsys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
bpy.ops.wm.open_mainfile(filepath=BL + '/low.blend')
S = cpu(8, (1600, 900)); o = bpy.data.objects['low']; me = o.data
panel = np.empty(len(me.polygons), np.int32); me.attributes['panel'].data.foreach_get('value', panel)
me.materials.clear()
for i in range(int(panel.max()) + 1):
    m = bpy.data.materials.new(f'p{i}'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*colorsys.hsv_to_rgb((i * 0.381) % 1, .75, .6), 1); b.inputs['Roughness'].default_value = .9; me.materials.append(m)
me.polygons.foreach_set('material_index', panel)
wm = o.modifiers.new('w', 'WIREFRAME'); wm.thickness = .0006; wm.use_replace = False; wm.material_offset = 100
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1,1,1,1); bg.inputs[1].default_value = .7
c = bpy.data.cameras.new('c'); c.lens = 50; cam = bpy.data.objects.new('c', c); S.collection.objects.link(cam); S.camera = cam
for n, loc in (('a', (1.6, -2.4, 1.9)), ('b', (-1.9, 2.2, 1.5))):
    cam.location = loc; cam.rotation_euler = (Vector((0, 0, .38)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    S.render.filepath = f'{W}/panels_{n}.png'; bpy.ops.render.render(write_still=True)

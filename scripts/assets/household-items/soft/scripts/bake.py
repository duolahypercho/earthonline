"""Bake normal (smoothed heavy), colour (generated, for large stains only) and AO onto the low mesh. Processor only."""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
RES = 4096
bpy.ops.wm.open_mainfile(filepath=BL + '/low.blend')
S = cpu(1); low = bpy.data.objects['low']
def append(f, new):
    with bpy.data.libraries.load(f) as (src, dst): dst.objects = ['heavy']
    o = dst.objects[0]; o.name = new; S.collection.objects.link(o); return o
def target(img):
    low.data.materials.clear()
    m = bpy.data.materials.new('bake'); m.use_nodes = True; low.data.materials.append(m)
    t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = img; m.node_tree.nodes.active = t
    low.data.polygons.foreach_set('material_index', np.zeros(len(low.data.polygons), np.int32))
def image(name, res=RES):
    i = bpy.data.images.new(name, res, res, alpha=True, float_buffer=True); i.colorspace_settings.name = 'Non-Color'
    i.generated_color = (0, 0, 0, 0); return i
def save(img, name):
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32); img.pixels.foreach_get(a)
    a = np.flipud(a.reshape(img.size[1], img.size[0], 4))  # top row first
    np.save(f'{W}/{name}.npy', a.astype(np.float16)); print('saved', name)
def select(src):
    bpy.ops.object.select_all(action='DESELECT')
    if src: src.select_set(True)
    low.select_set(True); bpy.context.view_layer.objects.active = low
B = S.render.bake
B.margin = 8; B.margin_type = 'EXTEND'
sm = append(BL + '/heavy_smooth.blend', 'src_smooth')
if 'custom_normal' in sm.data.attributes: sm.data.attributes.remove(sm.data.attributes['custom_normal'])
for p in sm.data.polygons: p.use_smooth = True
sm.data.materials.clear()
img = image('n'); target(img); select(sm)
bpy.ops.object.bake(type='NORMAL', use_selected_to_active=True, cage_extrusion=0.010, max_ray_distance=0.025, normal_space='TANGENT')
save(img, 'bake_normal')
bpy.data.objects.remove(sm)
hv = append(BL + '/heavy_round.blend', 'src_col')
mat = hv.data.materials[0]; nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
src = bsdf.inputs['Base Color'].links[0].from_socket
em = nt.nodes.new('ShaderNodeEmission'); nt.links.new(src, em.inputs[0])
out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); nt.links.new(em.outputs[0], out.inputs[0])
img = image('c', 2048); target(img); select(hv)
bpy.ops.object.bake(type='EMIT', use_selected_to_active=True, cage_extrusion=0.010, max_ray_distance=0.025)
save(img, 'bake_colour')   # linear
bpy.data.objects.remove(hv)
bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, -0.002))
w = bpy.data.worlds.new('w'); S.world = w; w.light_settings.distance = 0.25
S.cycles.samples = 48
img = image('a', 2048); target(img); select(None)
bpy.ops.object.bake(type='AO', use_selected_to_active=False)
save(img, 'bake_ao')

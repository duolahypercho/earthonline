"""Old against new, level 1, painted, in a doorway 25 cm deep under an even sky with no sun.
blender -b ... --python look.py -- <tag> <mode: path|game> [item ...]   writes ../renders/<tag>_<mode>_<item>_<view>_<old|new>.png
path: Cycles (real geometry shadows). game: no shadows at all, only sky light by normal times the ORM occlusion,
which is how flat the engine's shade is."""
import bpy, math, os, sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
F2 = os.path.dirname(HERE)
OLD = os.path.join(os.path.dirname(F2), 'front', 'out')
argv = sys.argv[sys.argv.index('--') + 1:]
tag, mode, items = argv[0], argv[1], argv[2:] or ['garage_door', 'garage_door_plain', 'garage_door_glazed']
lin = lambda c: tuple(((v / 255 + 0.055) / 1.055) ** 2.4 for v in c)
PAINT = lin((0xa5, 0x8f, 0x7a))
SKY, GROUND = (0.80, 0.90, 1.08), (0.30, 0.27, 0.23)


def surface(m, colour=None, tex=None, nrm=None, occ=None, paint=False):
    """rebuild one material."""
    nt = m.node_tree
    nodes, link = nt.nodes, nt.links.new
    out = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')

    def mul(a, b):
        n = nodes.new('ShaderNodeVectorMath'); n.operation = 'MULTIPLY'
        for i, v in enumerate((a, b)):
            if hasattr(v, 'is_linked'):
                link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v[:3]
        return n.outputs[0]
    base = tex.outputs['Color'] if tex else colour
    if paint:
        base = mul(base, PAINT)
    if mode == 'path':
        b = nodes.new('ShaderNodeBsdfPrincipled')
        if hasattr(base, 'is_linked'):
            link(base, b.inputs['Base Color'])
        else:
            b.inputs['Base Color'].default_value = (*base[:3], 1)
        b.inputs['Roughness'].default_value = 0.6
        if nrm:
            link(nrm, b.inputs['Normal'])
        link(b.outputs[0], out.inputs['Surface'])
        return
    normal = nrm or nodes.new('ShaderNodeNewGeometry').outputs['Normal']
    sep = nodes.new('ShaderNodeSeparateXYZ'); link(normal, sep.inputs[0])
    mr = nodes.new('ShaderNodeMapRange')
    link(sep.outputs['Z'], mr.inputs['Value'])
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = -1, 1
    mix = nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    link(mr.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (*GROUND, 1); mix.inputs[7].default_value = (*SKY, 1)
    light = mul(base, mix.outputs[2])
    if occ:
        k = nodes.new('ShaderNodeMapRange')            # draw.wgsl: ao = orm.r * 0.85 + 0.15
        link(occ, k.inputs['Value'])
        k.inputs['To Min'].default_value, k.inputs['To Max'].default_value = 0.15, 1.0
        light = mul(light, k.outputs[0])
    e = nodes.new('ShaderNodeEmission'); link(light, e.inputs['Color'])
    link(e.outputs[0], out.inputs['Surface'])


def plain(name, colour, pts):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], [tuple(range(len(pts)))])
    m = bpy.data.materials.new(name); m.use_nodes = True
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    surface(m, colour)


def render(glb, path, view):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=glb)
    for m in list(bpy.data.materials):
        nodes = m.node_tree.nodes
        b = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if b is None:
            continue
        src = lambda s: s.links[0].from_node if s.is_linked else None
        tex = src(b.inputs['Base Color'])
        while tex and tex.type != 'TEX_IMAGE':
            tex = next((src(i) for i in tex.inputs if i.is_linked), None)
        nm = src(b.inputs['Normal'])
        occ = None
        r = b.inputs['Roughness']
        if r.is_linked and r.links[0].from_node.type == 'SEPARATE_COLOR':
            occ = r.links[0].from_node.outputs['Red']
        metal = m.name.startswith(('steelbare', 'zinc', 'pane', 'seal', 'dark'))
        surface(m, (0.5, 0.5, 0.5), tex, nm.outputs[0] if nm else None, occ, paint=not metal)
    # Blender frame: front of the door faces -y, leaf face at y = 0
    wall = lin((0xcd, 0xb3, 0xa4))
    hw, top, d = 1.328, 2.278, -0.25
    plain('left', wall, [(-4.5, d, 0), (-hw, d, 0), (-hw, d, 3.4), (-4.5, d, 3.4)])
    plain('right', wall, [(hw, d, 0), (4.5, d, 0), (4.5, d, 3.4), (hw, d, 3.4)])
    plain('over', wall, [(-hw, d, top), (hw, d, top), (hw, d, 3.4), (-hw, d, 3.4)])
    plain('jl', wall, [(-hw, d, 0), (-hw, 0.06, 0), (-hw, 0.06, top), (-hw, d, top)])
    plain('jr', wall, [(hw, 0.06, 0), (hw, d, 0), (hw, d, top), (hw, 0.06, top)])
    plain('head', wall, [(-hw, d, top), (-hw, 0.06, top), (hw, 0.06, top), (hw, d, top)])
    plain('ground', lin((0x9a, 0x97, 0x90)), [(-9, -9, -0.006), (9, -9, -0.006), (9, 0.3, -0.006), (-9, 0.3, -0.006)])
    plain('behind', (0.02, 0.02, 0.02), [(-hw, 0.075, 0), (hw, 0.075, 0), (hw, 0.075, top), (-hw, 0.075, top)])
    w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes['Background']
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    mr = nt.nodes.new('ShaderNodeMapRange'); nt.links.new(sep.outputs['Z'], mr.inputs['Value'])
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = -0.08, 0.08
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    nt.links.new(mr.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (*GROUND, 1); mix.inputs[7].default_value = (*SKY, 1)
    nt.links.new(mix.outputs[2], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 1.0
    cam = bpy.data.cameras.new('c'); cam.lens = 34
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); sc.camera = o
    a = math.radians(0 if view == 'front' else 45)
    o.location = (4 * math.sin(a), -4 * math.cos(a), 1.6)
    o.rotation_euler = (Vector((0, 0, 1.12)) - o.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.samples = 64 if mode == 'path' else 8
    sc.cycles.use_denoising = mode == 'path'
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
    sc.render.resolution_x, sc.render.resolution_y = 1280, 720
    sc.view_settings.view_transform = 'Standard'
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


for item in items:
    for view in ('front', 'angle'):
        for name, root in (('old', OLD), ('new', os.path.join(F2, 'out'))):
            render(os.path.join(root, item, f'{item}_lod1.glb'), os.path.join(F2, 'renders', f'{tag}_{mode}_{item}_{view}_{name}.png'), view)

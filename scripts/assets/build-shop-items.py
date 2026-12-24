"""A walk-in shop's fittings as items of the shared library (`--house-plans`, eo-app `house_items`),
and the plan that places them, from the same room `build-furnished-rooms.py` pictures for the glass.

Each item is one GLB with one 2048 texture set of its own (colour, normal, occlusion-roughness-metal),
its lit and see-through parts beside it; front +Z, up +Y, its origin on the floor where the plan puts it.

  blender -b --factory-startup --python scripts/assets/build-shop-items.py -- [--items a,b] [--list] [--plan] [--threads N] [--tex N]
Writes external/household-items/<item>/<item>.glb, public/assets/items/<item>/{<item>.provenance.json,
collision.json} and, with --plan, public/data/interiors/house-plans.json. Processor only.
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lamp_faces import set_faces
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
spec = importlib.util.spec_from_file_location('rooms', os.path.join(HERE, 'build-furnished-rooms.py'))
rooms = importlib.util.module_from_spec(spec)
sys.modules['rooms'] = rooms
spec.loader.exec_module(rooms)
CAFE = rooms.CAFE
HW, D, RH = CAFE['size'][0] / 2, CAFE['size'][2], CAFE['size'][1]
BAR = D * 0.68
# the room is under a floor: its ceiling hangs this far below the storey's height (eo-render enterable_plans.rs `UNDER_SLAB_M`)
SLAB = 0.21
# the lamps' faces, cd/m2: each lamp's candela in the plan over the area its face shows from below
# (pendant bulb 0.0105 m2, track disc 0.00283 m2, wall globe 0.0176 m2). The pastry case's strip:
# estimate: 450 lm a metre, a common display-case strip, so 143 cd over 0.0152 m2.
FACES = {'cafe_pendants': 11700.0, 'cafe_tracks': 120000.0, 'cafe_wall_lamps': 2560.0, 'cafe_bar': 9450.0}

# item: (where its origin stands in the room (x, into it, up), triangles at most, textures' side)
FIXED = {
    'cafe_brick': ((-HW, D / 2, 0), 400, 2048),
    'cafe_back_bar': ((0, D, 0), 60000, 2048), 'cafe_bar': ((0, BAR, 0), 45000, 2048),
    'cafe_prints_left': ((-HW, 2.35, 1.45), 1500, 1024), 'cafe_prints_right': ((HW, 2.4, 1.6), 1500, 1024), 'cafe_shelves': ((HW, 2.8, 1.5), 16000, 2048),
    'cafe_panelling': ((HW, 2.4, 0), 6000, 2048), 'cafe_bench': ((HW, round(sum(CAFE['solid'][2][2:4]) / 2, 3), 0), 5000, 2048), 'cafe_wall_lamps': ((HW, 3.375, 2.3), 6000, 512),
    'cafe_tracks': ((0, 3.05, RH), 9000, 512), 'cafe_duct': ((0, D / 2, RH), 6000, 1024), 'cafe_beams': ((0, 3.3, RH), 1500, 1024),
    'cafe_tree': ((2.0, D * 0.14 + 0.05, 0), 22000, 2048), 'cafe_pendants': ((-0.2, BAR + 0.25, RH), 14000, 1024),
}
# each one picture on a few faces, made by build-shop-flats.py: where it stands in the room
FLAT = {'cafe_floor_oak': (0, 0, 0), 'cafe_menu_boards': (0, D, 2.42)}
# built alone, and placed where the record has them
ALONE = {
    'cafe_chair': (lambda b, m: rooms.bentwood_chair(b, 'near', 0, 0, 0, m, m['cane']), 6000, 1024),
    'cafe_table_60': (lambda b, m: rooms.bistro_table(b, 'near', 0, 0, m, 0.30, 0.74), 3500, 1024),
    'cafe_table_68': (lambda b, m: rooms.bistro_table(b, 'near', 0, 0, m, 0.34, 0.74), 3500, 1024),
    'cafe_stool': (lambda b, m: b.model('near', 'bar_chair_round_01', (0, 0, 0)), 8000, 1024),
}
# the buildings it goes into: each has a coffee shop on OpenStreetMap (ODbL, the 2026-11-29 extract), its
# shop door within 17 m of that, and room for the plan (eo-render tests/shopfront_door.rs lists those)
BUILDINGS = {
    '124890326': '599 3rd Street', '148325253': '242 Townsend Street', '237613735': '1392 9th Avenue', '243595702': '1410 Lombard Street', '260345840': '2121 Mission Street',
    '261105865': '3153 17th Street', '272691787': '2268 Chestnut Street', '164665521': '4201 Geary Boulevard', '259939099': '1008 Bush Street',
}
SOLID = {'cafe_back_bar', 'cafe_bar', 'cafe_bench', 'cafe_tree', *ALONE}


def linked(sock):
    return sock.links[0].from_socket if sock.is_linked else None


def kind_of(mat):
    p = rooms.principled(mat)
    if p.inputs['Emission Strength'].default_value > 1.0 and not p.inputs['Emission Strength'].is_linked:
        return 'lit'
    if p.inputs['Alpha'].is_linked:
        return 'leaf'
    return 'clear' if p.inputs['Alpha'].default_value < 0.99 else 'solid'


def own_mesh(o, dg):
    """`o` as a mesh of its own in world space, its first UVs called `m`, as every shader here reads them."""
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    me.transform(o.matrix_world)
    if o.matrix_world.determinant() < 0:
        me.flip_normals()
    lay = me.uv_layers
    first = next((l for l in lay if l.active_render), lay[0] if len(lay) else None)
    if first is None:
        lay.new(name='m')
    elif first.name != 'm':
        first.name = 'm'
    q = bpy.data.objects.new('part', me)
    bpy.context.scene.collection.objects.link(q)
    return q


def join(objs, name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = o.data.name = name
    o.data.uv_layers['m'].active_render = True
    return o


def tris(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)


def weld(me):
    """An imported mesh is split along its texture seams and sharp edges, and would open there as it is
    collapsed. Its corners keep their own UVs; its shading is by angle again."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5)
    bm.to_mesh(me)
    bm.free()
    if 'custom_normal' in me.attributes:
        me.attributes.remove(me.attributes['custom_normal'])
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(38))


def thin_out(objs, most):
    """The heaviest meshes collapsed, each keeping a like share, until all have `most` triangles together."""
    count = {o: tris(o) for o in objs}
    total = sum(count.values())
    if total <= most:
        return total
    lo, hi = 1, max(count.values())
    while lo < hi:  # the size every mesh over it is brought down to
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if sum(min(c, mid) for c in count.values()) <= most else (lo, mid - 1)
    for o, c in count.items():
        if c > lo:
            weld(o.data)
            d = o.modifiers.new('d', 'DECIMATE')
            d.ratio = lo / c
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.select_all(action='DESELECT')
            o.select_set(True)
            bpy.ops.object.modifier_apply(modifier='d')
    return total


def through_emission(mat, what):
    """The material's colour or its (1, roughness, metal) as light given off, to bake it as it is."""
    nt = mat.node_tree
    p = rooms.principled(mat)
    e = nt.nodes.new('ShaderNodeEmission')
    if what == 'colour':
        src = p.inputs['Base Color']
        (nt.links.new(linked(src), e.inputs[0]) if src.is_linked else setattr(e.inputs[0], 'default_value', tuple(src.default_value)))
    else:
        c = nt.nodes.new('ShaderNodeCombineColor')
        c.inputs[0].default_value = 1.0
        for i, k in ((1, 'Roughness'), (2, 'Metallic')):
            (nt.links.new(linked(p.inputs[k]), c.inputs[i]) if p.inputs[k].is_linked else setattr(c.inputs[i], 'default_value', p.inputs[k].default_value))
        nt.links.new(c.outputs[0], e.inputs[0])
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
    was = linked(out.inputs[0])
    nt.links.new(e.outputs[0], out.inputs[0])
    return lambda: (nt.links.new(was, out.inputs[0]), nt.nodes.remove(e))


def bake_maps(o, name, side):
    """The solid part's own unwrap and its three pictures; one material in place of all."""
    sc = bpy.context.scene
    lay = o.data.uv_layers.new(name='atlas')
    o.data.uv_layers.active = lay
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=3.0 / side, margin_method='SCALED', rotate=True, rotate_method='AXIS_ALIGNED', shape_method='AABB')  # boxes: the exact outlines take minutes
    bpy.ops.object.mode_set(mode='OBJECT')
    mats = [m for m in o.data.materials]
    made = {}
    for what in ('colour', 'orm', 'normal'):
        im = bpy.data.images.new(f'{name}_{what}', side, side, alpha=False, float_buffer=False)
        if what != 'colour':
            im.colorspace_settings.name = 'Non-Color'
        undo = []
        for m in set(mats):
            t = m.node_tree.nodes.new('ShaderNodeTexImage')
            t.image = im
            m.node_tree.nodes.active = t
            undo.append(lambda m=m, t=t: m.node_tree.nodes.remove(t))
            if what != 'normal':
                undo.append(through_emission(m, what))
        sc.render.bake.margin = 4
        bpy.ops.object.bake(type='NORMAL' if what == 'normal' else 'EMIT', use_clear=True, uv_layer='atlas')
        for u in undo:
            u()
        made[what] = im
    m = bpy.data.materials.new(name)
    nt, p = m.node_tree, rooms.principled(m)
    tex = {}
    for what, im in made.items():
        tex[what] = nt.nodes.new('ShaderNodeTexImage')
        tex[what].image = im
    nt.links.new(tex['colour'].outputs[0], p.inputs['Base Color'])
    s = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(tex['orm'].outputs[0], s.inputs[0])
    nt.links.new(s.outputs[1], p.inputs['Roughness'])
    nt.links.new(s.outputs[2], p.inputs['Metallic'])
    n = nt.nodes.new('ShaderNodeNormalMap')
    nt.links.new(tex['normal'].outputs[0], n.inputs['Color'])
    nt.links.new(n.outputs[0], p.inputs['Normal'])
    o.data.materials.clear()
    o.data.materials.append(m)
    o.data.polygons.foreach_set('material_index', [0] * len(o.data.polygons))
    for l in [l.name for l in o.data.uv_layers if l.name != 'atlas']:
        o.data.uv_layers.remove(o.data.uv_layers[l])
    o.data.uv_layers['atlas'].active_render = True


def one_only(o):
    """A part drawn with its own maps: its shader's UVs alone."""
    for l in [l.name for l in o.data.uv_layers if l.name != 'm']:
        o.data.uv_layers.remove(o.data.uv_layers[l])
    return o


def export(name, objs, origin, most, side, sources):
    t0 = time.time()
    dg = bpy.context.evaluated_depsgraph_get()
    parts = [own_mesh(o, dg) for o in objs]
    for o in parts:
        o.data.transform(Matrix.Translation(-Vector(origin)))
    by = {}
    for o in parts:
        by.setdefault(kind_of(o.data.materials[0]) if len(o.data.materials) else 'solid', []).append(o)
    was = thin_out(parts, most)
    out = []
    for kind, group in by.items():
        o = join(group, name if kind == 'solid' else f'{name}_{kind}')
        if kind == 'solid':
            bake_maps(o, name, side)
        else:
            one_only(o)
        out.append(o)
    n = sum(tris(o) for o in out)
    folder = os.path.join(ROOT, 'external', 'household-items', name)
    os.makedirs(folder, exist_ok=True)
    glb = os.path.join(folder, f'{name}.glb')
    bpy.ops.object.select_all(action='DESELECT')
    for o in out:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', use_selection=True, export_yup=True, export_tangents=False, export_image_format='AUTO', export_animations=False, export_cameras=False, export_lights=False)
    co = np.concatenate([np.array([v.co[:] for v in o.data.vertices]) for o in out])
    lo, hi = co.min(0), co.max(0)
    data = open(glb, 'rb').read()
    if name in FACES:
        data = set_faces(data, FACES[name])
        open(glb, 'wb').write(data)
    here = os.path.join(ROOT, 'public', 'assets', 'items', name)
    os.makedirs(here, exist_ok=True)
    box = dict(min=[round(float(v), 4) for v in (lo[0], lo[2], -hi[1])], max=[round(float(v), 4) for v in (hi[0], hi[2], -lo[1])])
    json.dump(dict(item=name, front='+Z', boxes=[box] if name in SOLID else []), open(os.path.join(here, 'collision.json'), 'w'), indent=1)
    entry = dict(path=f'external/household-items/{name}/{name}.glb', sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), triangles=n, dimensionsM=[round(float(v), 4) for v in (hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1])])
    entry.update(sourceSha256=entry['sha256'], sourceBytes=entry['bytes'])
    json.dump(dict(version=f'items-{name}-v1', title=name.replace('_', ' '), author='Earth Online, with Poly Haven and ambientCG models and surfaces', page='https://polyhaven.com', licence='CC0-1.0',
                   changes=['built by scripts/assets/build-shop-items.py; its materials baked into one texture set', f'{was} triangles brought to {n}'],
                   front='+Z', bulb=None, assets={name: entry}, sources=sources), open(os.path.join(here, f'{name}.provenance.json'), 'w'), indent=1)
    print(f'[item] {name}: {was} -> {n} triangles, {len(data) / 1e6:.1f} MB, {" ".join(f"{v:.2f}" for v in hi - lo)} m, {time.time() - t0:.0f} s', flush=True)
    for o in out:
        bpy.data.objects.remove(o)


def sources_of(objs):
    names = sorted({f.filepath.replace('\\', '/').split('/cc0/')[-1].removeprefix('polyhaven').strip('/-') for o in objs for m in o.data.materials if m for f in [n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]})
    out = []
    for n in names:
        if 'rooms-generated' in n:
            out.append(dict(file=n.split('/')[-1], made='image generator, for this project (external/cc0/rooms-generated/README.json)'))
        elif n.startswith('ambientcg/'):
            q = n.split('/')[1]
            out.append(dict(asset=q, page=f'https://ambientcg.com/view?id={q}', licence='CC0-1.0'))
        else:
            q = n.replace('models/', '').split('/')[0]
            out.append(dict(asset=q, page=f'https://polyhaven.com/a/{q}', licence='CC0-1.0'))
    return [dict(t) for t in sorted({tuple(d.items()) for d in out})]


def plan(greens):
    """The cafe as a plan of the shared kind, in plan metres: x from the outline's left, y in from its front."""
    wall = 0.2
    px, py = lambda x: round(x + HW + wall, 3), lambda y: round(y + wall, 3)
    place = lambda i, asset, x, y, up=0.0, yaw=0.0: dict(id=i, asset=f'items/{asset}', at=[px(x), py(y), round(up, 3)], yaw_deg=round(yaw, 1), room='shop')
    put = [place(k[5:].replace('_', '-'), k, at[0], at[1], at[2] - (SLAB if at[2] == RH else 0)) for k, (at, _, _) in FIXED.items()]
    put += [place(k[5:].replace('_', '-'), k, *at) for k, at in FLAT.items()]
    for i, (x, y, r, _) in enumerate(CAFE['tables']):
        put.append(place(f'table-{i}', 'cafe_table_68' if r > 0.32 else 'cafe_table_60', x, y))
    for i, (x, y, h, high, _) in enumerate(CAFE['seats']):
        if high > 0.6 or high < 0.48:
            put.append(place(f'seat-{i}', 'cafe_stool' if high > 0.6 else 'cafe_chair', x, y, 0.0, (180.0 - h) % 360.0))
    for i, (item, (x, y, z), turn, _) in enumerate(greens):
        put.append(place(f'plant-{i}', item, x, y, z, math.degrees(turn) % 360))
    warm = [1.0, 0.76, 0.5]  # 3000 K, linear, as the engine's other lamps
    lamps = [dict(id=f'pendant-{i}', at=[px(x), py(BAR + 0.25), round(RH - SLAB - 1.2, 2)], color=warm, candela=160.0, belongs_to='pendants') for i, x in enumerate((-1.45, -0.2, 1.05))]
    lamps += [dict(id=f'track-{i}', at=[px(x), py(y), round(RH - SLAB - 0.2, 2)], color=warm, candela=420.0, belongs_to='tracks') for i, (x, y) in enumerate((x, y) for x in (-1.3, 1.3) for y in (1.1, 2.4, 3.7, 5.0))]
    lamps += [dict(id=f'wall-{i}', at=[px(HW - 0.18), py(y), 2.38], color=warm, candela=45.0, belongs_to='wall-lamps') for i, y in enumerate((1.75, 5.0))]
    # strong enough together for the direct light EN 12464-1 asks for: 200 lx on the tables (a
    # self-service restaurant), 300 lx along the counter (a buffet)
    def lux(kind, x, y, up):
        got = 0.0
        for l in (l for l in lamps if l['id'].startswith(kind)):
            d = [a - b for a, b in zip(l['at'], (px(x), py(y), up))]
            r2 = sum(q * q for q in d)
            got += l['candela'] * d[2] / r2 ** 1.5
        return got
    tables = [(x, y, h) for x, y, _, h in CAFE['tables']]
    counter = [(x, BAR, 1.1) for x in (-1.5, -0.75, 0.0, 0.75, 1.5)]
    mean = lambda kind, at: sum(lux(kind, *p) for p in at) / len(at)
    k = (200.0 - mean('wall', tables) - mean('pendant', tables)) / mean('track', tables)
    q = (300.0 - mean('wall', counter) - k * mean('track', counter)) / mean('pendant', counter)
    for l in lamps:
        l['candela'] = round(l['candela'] * (k if l['id'].startswith('track') else q if l['id'].startswith('pendant') else 1.0), 1)
    print('[lamps]', {l['id']: l['candela'] for l in lamps}, f"tables {sum(mean(q, tables) for q in ('track', 'pendant', 'wall')):.0f} lx, counter {sum(mean(q, counter) for q in ('track', 'pendant', 'wall')):.0f} lx", flush=True)
    w, dp = round(2 * HW + 2 * wall, 3), round(D + 2 * wall, 3)
    return [dict(  # where people stand and sit stays in cafe-01.json, by the plan's id
        id='cafe-01', archetype='shop', storeys=1, front_width_m=w, depth_m=dp, exterior_wall_m=wall, opt_in=True, fixed=True, true_lux=True,
        needs=dict(mirror=False, clear_width_m=w, clear_depth_m=dp, sill_m=[-0.2, 0.2], storeys_above=True, entry='shop', records=[f'sf-building-{k}' for k in BUILDINGS]),
        levels=[dict(height_m=RH, rooms=[dict(id='shop', kind='shop', rect=[wall, wall, round(w - wall, 3), round(dp - wall, 3)])],
                     doors=[dict(id='front', **{'from': 'outside'}, to='shop', at=[px(CAFE['door'][0]), wall], width_m=1.0, type='entry')])],
        finishes=[dict(name='cafe', by_kind=dict(shop=dict(wall_color_srgb='#E8E4DA', floor='oak', ceiling_color_srgb='#E6E4DE', base_trim_color_srgb='#E8E4DA', base_trim_height_m=0.14)))],
        placements=put, lamps=lamps)]


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    arg = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    want = set(arg('--items', '').split(',')) - {''}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = 'CPU', 1, False
    sc.render.threads_mode, sc.render.threads = 'FIXED', int(arg('--threads', '3'))
    b = rooms.Room(seed=18, **rooms.SHOP)
    if want - set(ALONE) or '--list' in argv or '--plan' in argv:
        rooms.cafe(b)
    bpy.context.view_layer.update()
    items = {}
    for g in b.groups.values():
        for o in g:
            items.setdefault(o['item'], []).append(o)
    if '--list' in argv:
        dg = bpy.context.evaluated_depsgraph_get()
        for k, objs in sorted(items.items()):
            print(f'[list] {k}: {len(objs)} parts, {sum(len(o.evaluated_get(dg).to_mesh().polygons) for o in objs)} faces')
    if '--plan' in argv:
        where = os.path.join(ROOT, 'public', 'data', 'interiors', 'house-plans.json')
        json.dump(plan(b.greens), open(where, 'w'))
        print('[plan]', where)
    first = {}
    for item, at, turn, _ in b.greens:
        first.setdefault(item, (at, turn))
    side = lambda s: int(arg('--tex', s))
    for name in sorted(want):
        if name in ALONE:
            make, most, s = ALONE[name]
            b.item = name
            m, _, _ = rooms.cafe_materials()
            before = len(b.groups['near'])
            make(b, m)
            bpy.context.view_layer.update()
            objs = b.groups['near'][before:]
            origin = (0, 0, 0)
        elif name in FIXED:
            origin, most, s = FIXED[name]
            objs = items[name]
        else:  # a plant, as it stands the first time
            at, turn = first[name]
            objs = [o for o in items[name] if (o.matrix_world.translation - Vector(at)).length < 0.6][:4]
            origin, most, s = at, 6000, 1024
        for o in sc.objects:  # a bake loads all that would be rendered
            o.hide_render = True
        export(name, objs, origin, most, side(s), sources_of(objs))


if __name__ == '__main__':
    main()

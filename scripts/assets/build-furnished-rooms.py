"""The rooms behind the windows, furnished with real models (`--hybrid-rooms`, the atlas half).

Same picture format as build-hybrid-rooms-v1.py (five walls, three see-through depth cards a room;
its capture code is used as it is), with what that one lacks:
  * furniture and goods from Poly Haven models and measured surfaces (CC0), at real sizes;
  * 512 pixels a wall in place of 256;
  * the lamps' own shading and soft contact shadows in the colour, not occlusion alone;
  * what metal, glass and varnish mirror of their room, which an unlit colour cannot show.
Rooms are built at the size the shader draws a shop bay (RW x RH x D below), so nothing is stretched.

  blender -b --factory-startup --python scripts/assets/build-furnished-rooms.py -- --room 18 --out DIR
      [--view]      also a straight render of the room from the street, to judge the pictures against
      [--samples N] [--threads N] [--quad N]
      [--faces back,left]   a share of the faces, to bake a room in several processes at once
Processor only. Sources: external/cc0 (rooms-2026-12-23.json, rooms-textures-2026-12-23.json) and
external/cc0/rooms-generated (printed matter made with an image generator: menu, labels, art).
"""
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
import types

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CC0 = os.path.join(ROOT, 'external', 'cc0')
spec = importlib.util.spec_from_file_location('v1', os.path.join(HERE, 'build-hybrid-rooms-v1.py'))
v1 = importlib.util.module_from_spec(spec)
sys.modules['v1'] = v1
spec.loader.exec_module(v1)

CAFE = json.load(open(os.path.join(ROOT, 'public', 'data', 'interiors', 'cafe-01.json')))  # where people walk, sit and work

SHOP = dict(rw=5.3, rh=3.9, depth=6.7)  # a 4.2 m bay under a 3 m head, as rooms.wgsl frames it
# the panes a room is seen through, by the room's width: sill, middle to side, head (offices, lobbies and shops as
# `rm_office_floor` and `rm_hybrid_room` frame them. estimate: a home's, the kit's usual home window, 1.1 x 1.6 m
# (window_joinery.rs `FAR_HOME_M`), in the middle of a wall along which the game sets each home's own window)
PANES = {5.7: (0.75, 1.5, 2.65), 8.2: (0.12, 2.1, 3.12), 5.3: (0.25, 2.1, 3.25), 3.4: (0.75, 0.55, 2.35)}


def aov(mat, colour, rough, glow=0.0):
    """The three outputs the capture reads. `colour` and `rough` are a socket or a value."""
    nt = mat.node_tree
    for name, v in (('albedo_aov', colour), ('rough_aov', rough), ('emit_aov', glow)):
        n = nt.nodes.new('ShaderNodeOutputAOV')
        n.aov_name = name
        sock = n.inputs['Color'] if name == 'albedo_aov' else n.inputs['Value']
        if hasattr(v, 'links'):
            nt.links.new(v, sock)
        elif name == 'albedo_aov':
            sock.default_value = tuple(v)[:3] + (1.0,)
        else:
            sock.default_value = v


def principled(mat):
    return next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')


def plain(name, rgb, rough=0.5, metal=0.0, glow=0.0, glass=False):
    m = bpy.data.materials.new(name)
    p = principled(m)
    p.inputs['Base Color'].default_value = tuple(rgb) + (1.0,)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    if glow:
        p.inputs['Emission Color'].default_value = tuple(rgb) + (1.0,)
        p.inputs['Emission Strength'].default_value = glow
    if glass:
        p.inputs['Alpha'].default_value = 0.14
        m.surface_render_method = 'BLENDED'
    k = 0.14 if glass else 1.0  # the outputs add up through what is seen through
    aov(m, [q * k for q in rgb], rough * k, 1.0 if glow else 0.0)
    return m


def surface(name, folder, metres, tint=(1, 1, 1), rough_add=0.0, turn=0.0, bump=1.0, path=None):
    """A measured surface: colour, normal and roughness maps over `metres`, by the mesh's own UVs (in metres)."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    p = principled(m)
    uv = N.new('ShaderNodeUVMap')
    mp = N.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (1 / metres, 1 / metres, 1)
    mp.inputs['Rotation'].default_value = (0, 0, turn)
    L.new(uv.outputs[0], mp.inputs[0])

    def tex(role, data, ambient):
        if folder.startswith('ambientcg/'):
            d = os.path.join(CC0, folder)
            f = f'{os.path.basename(folder)}_2K-JPG_{ambient}.jpg'
        else:
            d = os.path.join(CC0, 'polyhaven', folder)
            f = next(x for x in sorted(os.listdir(d)) if x.endswith('2k.jpg') and role(x))
        t = N.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(os.path.join(d, f), check_existing=True)
        if data:
            t.image.colorspace_settings.name = 'Non-Color'
        L.new(mp.outputs[0], t.inputs[0])
        return t
    col = tex(lambda x: '_nor' not in x and '_arm' not in x and '_disp' not in x and '_rough' not in x, False, 'Color')
    arm = tex(lambda x: '_arm' in x, True, 'Roughness')  # its green is all that is read
    nor = tex(lambda x: '_nor_gl' in x, True, 'NormalGL')
    mul = N.new('ShaderNodeMix')
    mul.data_type, mul.blend_type = 'RGBA', 'MULTIPLY'
    mul.inputs[0].default_value = 1.0
    a, b = [s for s in mul.inputs if s.type == 'RGBA'][:2]
    out = next(s for s in mul.outputs if s.type == 'RGBA')
    L.new(col.outputs[0], a)
    b.default_value = tuple(tint) + (1.0,)
    sep = N.new('ShaderNodeSeparateColor')
    L.new(arm.outputs[0], sep.inputs[0])
    r = N.new('ShaderNodeMath')
    r.operation = 'ADD'
    r.use_clamp = True
    r.inputs[1].default_value = rough_add
    L.new(sep.outputs[1], r.inputs[0])
    nm = N.new('ShaderNodeNormalMap')
    nm.inputs['Strength'].default_value = bump
    L.new(nor.outputs[0], nm.inputs['Color'])
    L.new(out, p.inputs['Base Color'])
    L.new(r.outputs[0], p.inputs['Roughness'])
    L.new(nm.outputs[0], p.inputs['Normal'])
    aov(m, out, r.outputs[0])
    return m


def printed(name, file, cell=(0, 0, 1, 1), rough=0.75):
    """Printed or chalked matter: `cell` (u0, v0, u1, v1) of a picture over the face's 0..1 UVs."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    p = principled(m)
    uv = nt.nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'unit'
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (cell[0], cell[1], 0)
    mp.inputs['Scale'].default_value = (cell[2] - cell[0], cell[3] - cell[1], 1)
    t = nt.nodes.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(os.path.join(CC0, 'rooms-generated', file), check_existing=True)
    nt.links.new(uv.outputs[0], mp.inputs[0])
    nt.links.new(mp.outputs[0], t.inputs[0])
    nt.links.new(t.outputs[0], p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = rough
    aov(m, t.outputs[0], rough)
    return m


def model_files(name):
    """A library model's file; else the parts of one of the household items (external/household-items), as their list
    names them: a newer version of a part lies in the same folder, and both at once would shadow each other black."""
    f = os.path.join(CC0, 'polyhaven-models', name, f'{name}.gltf')
    if os.path.exists(f):
        return [f]
    listed = json.load(open(os.path.join(ROOT, 'native', 'assets', 'household-items.json')))['files']
    return [os.path.join(ROOT, 'external', 'household-items', q) for q in sorted(q['path'] for q in listed) if q.startswith(name + '/')]


class Room(v1.RoomSceneBuilder):
    def __init__(self, seed, **size):
        super().__init__(seed=seed, **size)
        self.rng = random.Random(seed * 7919 + 11)
        self.models, self.bounds = {}, {}
        self.item = 'shell'  # what is being built, for build-shop-items.py
        self.greens = []     # the plants, each an item of its own there: (item, at, turn)
        self.groups['near'] = []  # stands out from the walls: only in the solid room near the glass, a flat picture of it would lie

    def _keep(self, group, obj):
        if obj.name not in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.link(obj)
        self.groups[group].append(obj)
        obj['item'] = self.item
        return obj

    def box(self, group, x, y, z, mat, bevel=0.004, turn=0.0, front=None):
        """A box over the ranges `x`, `y`, `z`, its edges rounded as wood and stone are, UVs in metres
        (`unit`: 0..1 over the face towards the street). `front` another material for that face."""
        (x0, x1), (y0, y1), (z0, z1) = x, y, z
        c = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        d = Vector((x1 - x0, y1 - y0, z1 - z0))
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=d, verts=bm.verts)
        b = min(bevel, min(d) * 0.3)
        if b > 0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=b, segments=2, affect='EDGES', profile=0.5)
        uv, unit = bm.loops.layers.uv.new('m'), bm.loops.layers.uv.new('unit')
        shift = Vector((self.rng.random() * 3, self.rng.random() * 3))
        for f in bm.faces:
            n = f.normal
            k = max(range(3), key=lambda i: abs(n[i]))
            f.smooth = True
            if front is not None and k == 1 and n.y < -0.9:
                f.material_index = 1
            for l in f.loops:
                p = l.vert.co
                a = {0: (p.y, p.z), 1: (p.x, p.z), 2: (p.x, p.y)}[k]
                l[uv].uv = Vector(a) + shift
                l[unit].uv = (p.x / d.x + 0.5, p.z / d.z + 0.5)
        me = bpy.data.meshes.new(self._next_name('box'))
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        if front is not None:
            me.materials.append(front)
        me.set_sharp_from_angle(angle=math.radians(35))
        o = bpy.data.objects.new(me.name, me)
        o.location = c
        o.rotation_euler = (0, 0, turn)
        return self._keep(group, o)

    def wall(self, group, corners, mat):
        """A flat wall, floor or ceiling facing in; UVs in metres from its first corner."""
        p = [Vector(c) for c in corners]
        u, v = (p[1] - p[0]), (p[3] - p[0])
        me = bpy.data.meshes.new(self._next_name('wall'))
        me.from_pydata(p, [], [(0, 1, 2, 3)])
        l = me.uv_layers.new(name='m')
        for i, q in enumerate(((0, 0), (u.length, 0), (u.length, v.length), (0, v.length))):
            l.data[i].uv = q
        me.materials.append(mat)
        return self._keep(group, bpy.data.objects.new(me.name, me))

    def lathe(self, group, at, profile, mat, sides=40, smooth=40):
        """A turned thing: `profile` (radius, height) from the bottom up, standing at `at`."""
        verts, faces = [], []
        for r, z in profile:
            verts += [(r * math.cos(v1.TAU * s / sides), r * math.sin(v1.TAU * s / sides), z) for s in range(sides)]
        for i in range(len(profile) - 1):
            for s in range(sides):
                t = (s + 1) % sides
                faces.append((i * sides + s, i * sides + t, (i + 1) * sides + t, (i + 1) * sides + s))
        me = bpy.data.meshes.new(self._next_name('lathe'))
        me.from_pydata(verts, [], faces)
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.set_sharp_from_angle(angle=math.radians(smooth))
        # UVs in metres: a face that lies flat as seen from above, one that stands round and up
        lay, girth, k = me.uv_layers.new(name='m'), v1.TAU * max(r for r, _ in profile), 0
        for i, ((r0, z0), (r1, z1)) in enumerate(zip(profile, profile[1:])):
            flat = abs(r1 - r0) > abs(z1 - z0)
            for q in range(sides):
                for ring, step in ((i, q), (i, q + 1), (i + 1, q + 1), (i + 1, q)):
                    x, y, z = verts[ring * sides + step % sides]
                    lay.data[k].uv = (x, y) if flat else (girth * step / sides, z)
                    k += 1
        me.materials.append(mat)
        o = bpy.data.objects.new(me.name, me)
        o.location = at
        return self._keep(group, o)

    def tube(self, group, points, r, mat):
        cu = bpy.data.curves.new(self._next_name('tube'), 'CURVE')
        cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = '3D', r, 4, True
        s = cu.splines.new('BEZIER')
        s.bezier_points.add(len(points) - 1)
        for b, p in zip(s.bezier_points, points):
            b.co = p
            b.handle_left_type = b.handle_right_type = 'AUTO'
        cu.materials.append(mat)
        return self._keep(group, bpy.data.objects.new(cu.name, cu))

    def model(self, group, name, at, turn=0.0, scale=1.0, only=None, stand=True):
        """A Poly Haven model at its real size: `only` the parts whose names end so. `at` is where
        its underside's middle stands (or its top hangs, `stand` False)."""
        if name not in self.models:
            before = set(bpy.data.objects)
            for f in model_files(name):
                bpy.ops.import_scene.gltf(filepath=f)
            bpy.context.view_layer.update()
            new = [o for o in bpy.data.objects if o not in before]
            self.models[name] = [(o.name, o.data, o.matrix_world.copy()) for o in new if o.type == 'MESH']
            # a household item in several files carries its pictures in one of them: the others' materials take them by name
            drawn = {m.name.split('.')[0]: m for _, d, _ in self.models[name] for m in d.materials if principled(m).inputs['Base Color'].is_linked}
            for _, d, _ in self.models[name]:
                for i, m in enumerate(d.materials):
                    if not principled(m).inputs['Base Color'].is_linked:
                        d.materials[i] = drawn.get(m.name.split('.')[0], m)
            for m in {m for _, d, _ in self.models[name] for m in d.materials}:
                p = principled(m)
                src = [p.inputs[k].links[0].from_socket if p.inputs[k].is_linked else p.inputs[k].default_value for k in ('Base Color', 'Roughness')]
                if 'glass' in m.name.lower() and not p.inputs['Alpha'].is_linked:
                    p.inputs['Transmission Weight'].default_value = 0.0
                    p.inputs['Alpha'].default_value = 0.25
                    src = [(0.02, 0.02, 0.02), 0.03]
                elif p.inputs['Alpha'].is_linked:  # a leaf: only where it is, the outputs add up through its cut-outs
                    nt, a = m.node_tree, p.inputs['Alpha'].links[0].from_socket
                    for i in range(2):
                        k = nt.nodes.new('ShaderNodeVectorMath' if i == 0 else 'ShaderNodeMath')
                        k.operation = 'MULTIPLY'
                        for q, w in ((0, src[i]), (1, a)):
                            if hasattr(w, 'links'):
                                nt.links.new(w, k.inputs[q])
                            else:
                                k.inputs[q].default_value = tuple(w)[:3] if i == 0 else w
                        src[i] = k.outputs[0]
                aov(m, *src)
            for o in new:
                bpy.data.objects.remove(o)
        kept = self.item
        if name in ('calathea_orbifolia_01', 'potted_plant_04'):
            self.item = 'cafe_' + ('pot_plant' if only is None else 'calathea' + only)
            self.greens.append((self.item, tuple(at), turn, kept))
        parts = [q for q in self.models[name] if only is None or q[0].endswith(only)]
        assert parts, (name, only, [q[0] for q in self.models[name]])
        if (name, only) not in self.bounds:
            lo, hi = np.full(3, 1e9), np.full(3, -1e9)
            for _, d, w in parts:
                co = np.empty(len(d.vertices) * 3, dtype=np.float32)
                d.vertices.foreach_get('co', co)
                co = co.reshape(-1, 3) @ np.array(w.to_3x3()).T + np.array(w.translation)
                lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
            self.bounds[name, only] = Vector(lo), Vector(hi)
        lo, hi = self.bounds[name, only]
        base = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z if stand else hi.z))
        place = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, 'Z') @ Matrix.Scale(scale, 4) @ Matrix.Translation(-base)
        for n, d, w in parts:
            o = bpy.data.objects.new(self._next_name(name), d)
            o.matrix_world = place @ w
            self._keep(group, o)
        self.item = kept

    def plant(self, group, name, which, at, turn, scale):
        """One of a file's several plants, bark and leaves together, rooted at `at`."""
        self.model(group, name, at, turn, scale, only=f'bark_{which}')
        lo, hi = self.bounds[name, f'bark_{which}']
        if (name, f'leaves_{which}') not in self.bounds:
            self.bounds[name, f'leaves_{which}'] = lo, hi
        self.model(group, name, at, turn, scale, only=f'leaves_{which}')

    def spot(self, at, to, watts, angle=50, size=0.04):
        ld = bpy.data.lights.new(self._next_name('spot'), 'SPOT')
        ld.energy, ld.spot_size, ld.spot_blend, ld.shadow_soft_size = watts, math.radians(angle), 0.6, size
        o = bpy.data.objects.new(ld.name, ld)
        o.location = at
        o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.scene.collection.objects.link(o)
        self.lights.append(o)


# ---- things a cafe has that the library does not

def mug(b, group, at, mat, r=0.041, h=0.092, turn=0.0):
    x, y, z = at
    b.lathe(group, at, [(0.0, 0.0), (r * 0.72, 0.0), (r * 0.92, h * 0.12), (r, h * 0.45), (r, h), (r - 0.004, h), (r - 0.005, h * 0.4), (r * 0.6, 0.012), (0.0, 0.01)], mat, sides=28)
    c, s = math.cos(turn), math.sin(turn)
    b.tube(group, [(x + c * q, y + s * q, z + k) for q, k in ((r * 0.95, h * 0.82), (r + 0.026, h * 0.72), (r + 0.026, h * 0.36), (r * 0.95, h * 0.22))], 0.0045, mat)


def saucer(b, group, at, mat, r=0.075):
    b.lathe(group, at, [(0.0, 0.0), (r * 0.5, 0.0), (r, 0.012), (r - 0.003, 0.016), (r * 0.5, 0.006), (0.0, 0.005)], mat, sides=36)


def jar(b, group, at, r, h, fill, m):
    b.lathe(group, at, [(0.0, 0.0), (r, 0.0), (r, h), (r * 0.8, h + 0.02), (r * 0.8, h + 0.03)], m['glass'])
    b.lathe(group, at, [(0.0, 0.004), (r - 0.005, 0.004), (r - 0.005, h * b.rng.uniform(0.45, 0.85)), (0.0, h * 0.86)], fill, smooth=60)
    b.lathe(group, (at[0], at[1], at[2] + h + 0.02), [(0.0, 0.0), (r * 0.86, 0.0), (r * 0.86, 0.022), (r * 0.8, 0.028), (0.0, 0.028)], m['oak'])


def coffee_bag(b, group, at, label, m, w=0.095, h=0.235, turn=0.0):
    x, y, z = at
    b.box(group, (x - w / 2, x + w / 2), (y - 0.034, y + 0.034), (z, z + h * 0.86), m['kraft'], bevel=0.016, turn=turn, front=label)
    b.box(group, (x - w * 0.49, x + w * 0.49), (y - 0.006, y + 0.006), (z + h * 0.84, z + h), m['kraft'], bevel=0.003, turn=turn)


def espresso_machine(b, group, x, y, z, m):
    """A two-group machine, 0.78 x 0.52 x 0.50 m: polished body, two groups with handled filters, wands, a tray, warm cups on top."""
    st, bk = m['steel'], m['black']
    for sx in (-0.33, 0.33):
        for sy in (-0.19, 0.19):
            b.lathe(group, (x + sx, y + sy, z), [(0.0, 0.0), (0.022, 0.0), (0.018, 0.05), (0.0, 0.05)], bk, sides=20)
    b.box(group, (x - 0.39, x + 0.39), (y - 0.26, y + 0.26), (z + 0.05, z + 0.14), st, bevel=0.02)          # tray
    b.box(group, (x - 0.35, x + 0.35), (y - 0.255, y - 0.02), (z + 0.138, z + 0.146), bk, bevel=0.002)       # grate
    for i in range(17):
        gx = x - 0.33 + i * 0.041
        b.box(group, (gx - 0.004, gx + 0.004), (y - 0.25, y - 0.03), (z + 0.146, z + 0.152), st, bevel=0.0015)
    b.box(group, (x - 0.39, x + 0.39), (y - 0.02, y + 0.26), (z + 0.14, z + 0.36), st, bevel=0.012)          # back
    b.box(group, (x - 0.39, x + 0.39), (y - 0.20, y + 0.26), (z + 0.34, z + 0.485), m['enamel'], bevel=0.035)  # head
    b.box(group, (x - 0.36, x + 0.36), (y - 0.206, y - 0.19), (z + 0.375, z + 0.45), st, bevel=0.006)
    for sx in (-0.34, 0.34):
        b.box(group, (x + sx - 0.05, x + sx + 0.05), (y - 0.03, y + 0.02), (z + 0.14, z + 0.36), st, bevel=0.01)
    for i, sx in enumerate((-0.17, 0.17)):
        b.lathe(group, (x + sx, y - 0.13, z + 0.275), [(0.0, 0.0), (0.036, 0.0), (0.04, 0.02), (0.04, 0.05), (0.05, 0.06), (0.05, 0.085), (0.0, 0.085)], st)
        b.tube(group, [(x + sx, y - 0.16, z + 0.297), (x + sx * 1.02, y - 0.23, z + 0.292), (x + sx * 1.05, y - 0.31, z + 0.28)], 0.013, bk)
        b.tube(group, [(x + sx, y - 0.13, z + 0.28), (x + sx, y - 0.13, z + 0.245)], 0.008, st)
        for k in (-1, 0, 1):
            b.lathe(group, (x + sx + k * 0.03, y - 0.2, z + 0.405), [(0.0, 0.0), (0.009, 0.0), (0.009, 0.012), (0.0, 0.012)], bk, sides=16)
        mug(b, group, (x + sx - 0.01, y - 0.13, z + 0.152), m['china'], r=0.034, h=0.062, turn=0.6 + i)
    for sx in (-0.31, 0.31):
        b.tube(group, [(x + sx, y - 0.17, z + 0.36), (x + sx * 1.06, y - 0.24, z + 0.32), (x + sx * 1.1, y - 0.25, z + 0.18)], 0.0055, st)
        b.lathe(group, (x + sx * 1.02, y - 0.215, z + 0.40), [(0.0, 0.0), (0.02, 0.0), (0.02, 0.03), (0.0, 0.03)], bk, sides=20)
    b.lathe(group, (x, y - 0.207, z + 0.405), [(0.0, 0.0), (0.024, 0.0), (0.024, 0.01), (0.0, 0.01)], m['china'])
    for i in range(6):                                                                                       # rail and cups
        for j in range(3):
            if b.rng.random() < 0.85:
                q = (x - 0.3 + i * 0.12 + b.rng.uniform(-0.008, 0.008), y - 0.1 + j * 0.12)
                for k in range(b.rng.choice((1, 2, 2, 3))):
                    mug(b, group, (*q, z + 0.487 + k * 0.052), m['china'], r=0.038, h=0.06, turn=b.rng.uniform(0, 6))
    b.tube(group, [(x - 0.37, y - 0.18, z + 0.54), (x, y - 0.18, z + 0.54), (x + 0.37, y - 0.18, z + 0.54)], 0.005, st)


def grinder(b, group, x, y, z, m):
    b.box(group, (x - 0.09, x + 0.09), (y - 0.14, y + 0.14), (z, z + 0.04), m['black'], bevel=0.012)
    b.box(group, (x - 0.075, x + 0.075), (y - 0.02, y + 0.13), (z + 0.03, z + 0.36), m['black'], bevel=0.025)
    b.lathe(group, (x, y + 0.02, z + 0.35), [(0.045, 0.0), (0.05, 0.03), (0.085, 0.12), (0.09, 0.22), (0.0, 0.225)], m['glass'])
    b.lathe(group, (x, y + 0.02, z + 0.355), [(0.0, 0.0), (0.043, 0.0), (0.08, 0.11), (0.0, 0.13)], m['beans'])
    b.tube(group, [(x, y - 0.02, z + 0.2), (x, y - 0.12, z + 0.19)], 0.02, m['steel'])


def bentwood_chair(b, group, x, y, turn, m, seat):
    """The cafe chair of steam-bent beech (the 1859 pattern): a round seat, a hoop back in a hoop, four splayed legs, a ring."""
    M = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(turn, 4, 'Z')  # its back is towards +y, unturned
    P = lambda *q: tuple(M @ Vector(q))
    w = m['beech']
    b.lathe(group, P(0, 0, 0.426), [(0, 0), (0.19, 0), (0.205, 0.008), (0.205, 0.026), (0.196, 0.034), (0.17, 0.034), (0, 0.03)], w, sides=48)
    b.lathe(group, P(0, 0, 0.457), [(0, 0.004), (0.15, 0.003), (0.168, 0.0)], seat, sides=48)
    b.tube(group, [P(-0.165, 0.235, 0.0), P(-0.155, 0.175, 0.24), P(-0.158, 0.155, 0.47), P(-0.175, 0.2, 0.70), P(-0.152, 0.222, 0.805), P(-0.088, 0.235, 0.882), P(0, 0.24, 0.91), P(0.088, 0.235, 0.882), P(0.152, 0.222, 0.805), P(0.175, 0.2, 0.70), P(0.158, 0.155, 0.47), P(0.155, 0.175, 0.24), P(0.165, 0.235, 0.0)], 0.0145, w)
    b.tube(group, [P(-0.09, 0.166, 0.44), P(-0.1, 0.195, 0.66), P(-0.087, 0.212, 0.735), P(-0.05, 0.222, 0.79), P(0, 0.226, 0.81), P(0.05, 0.222, 0.79), P(0.087, 0.212, 0.735), P(0.1, 0.195, 0.66), P(0.09, 0.166, 0.44)], 0.0105, w)
    for sx in (-1, 1):
        b.tube(group, [P(sx * 0.13, -0.13, 0.44), P(sx * 0.15, -0.155, 0.25), P(sx * 0.18, -0.2, 0.0)], 0.0145, w)
    ring = [P(0.158 * math.cos(a), 0.158 * math.sin(a) + 0.005, 0.235) for a in (v1.TAU * i / 12 for i in range(13))]
    b.tube(group, ring, 0.0085, w)


def bistro_table(b, group, x, y, m, r=0.34, h=0.74):
    """A marble round on a cast-iron pedestal with three feet."""
    b.lathe(group, (x, y, h - 0.022), [(0, 0), (r - 0.006, 0), (r, 0.006), (r, 0.018), (r - 0.004, 0.022), (0, 0.022)], m['marble_top'], sides=72)
    b.lathe(group, (x, y, 0.0), [(0, 0.06), (0.05, 0.06), (0.045, 0.09), (0.028, 0.13), (0.024, 0.2), (0.034, 0.24), (0.024, 0.28), (0.022, 0.6), (0.04, 0.66), (0.12, h - 0.024), (0, h - 0.023)], m['black'])
    for i in range(3):
        a = v1.TAU * i / 3 + 0.5
        c, s = math.cos(a), math.sin(a)
        b.tube(group, [(x + c * 0.03, y + s * 0.03, 0.13), (x + c * 0.13, y + s * 0.13, 0.085), (x + c * 0.25, y + s * 0.25, 0.016)], 0.015, m['black'])
    return h


def street_wall(b, paint, pane):
    """The wall the window is in. No camera sees it, but it throws the room's light back on all that faces the
    street, which without it stood before open night: its paint, and clear double glazing, which returns 14 % of
    the light (visible reflectance, ASHRAE Handbook of Fundamentals, 6 mm clear pair)."""
    hw, rh, (z0, w, z1) = b.rw / 2, b.rh, PANES[b.rw]
    b.groups.setdefault('front', [])
    for x0, x1, a, e, mat in ((-hw, hw, 0, z0, paint), (-hw, hw, z1, rh, paint), (-hw, -w, z0, z1, paint), (w, hw, z0, z1, paint), (-w, w, z0, z1, pane)):
        b.wall('front', [(x1, -0.03, a), (x0, -0.03, a), (x0, -0.03, e), (x1, -0.03, e)], mat).visible_camera = False


def cafe_materials():
    m = dict(
        white=surface('plaster', 'plastered_wall_04', 3.2, tint=(1.9, 1.84, 1.74)), ceil=surface('ceil', 'painted_plaster_wall', 2.0, tint=(1.25, 1.24, 1.2), bump=0.4),
        brick=surface('brick', 'brick_wall_006', 2.6), tile=surface('tile', 'long_white_tiles', 1.27), floor=surface('floor', 'laminate_floor_02', 1.7, turn=math.pi / 2),
        oak=surface('oak', 'oak_veneer_01', 1.83), oak_up=surface('oak_up', 'oak_veneer_01', 1.83, turn=math.pi / 2), walnut=surface('walnut', 'american_walnut_veneer', 1.0, turn=math.pi / 2),
        marble=surface('marble', 'ambientcg/Marble012', 1.3, tint=(1.45, 1.42, 1.33), rough_add=-0.1, bump=0.3), black=plain('black', (0.02, 0.02, 0.022), 0.42), steel=plain('steel', (0.62, 0.61, 0.59), 0.24, 1.0),
        galv=plain('galv', (0.52, 0.52, 0.5), 0.38, 0.6), enamel=plain('enamel', (0.05, 0.16, 0.15), 0.2), china=plain('china', (0.76, 0.74, 0.70), 0.22), china2=plain('china2', (0.10, 0.17, 0.22), 0.3),
        glass=plain('clear glass', (0.75, 0.8, 0.78), 0.05, glass=True), kraft=plain('kraft', (0.42, 0.29, 0.18), 0.8), beans=plain('beans', (0.055, 0.026, 0.013), 0.45),
        oats=plain('oats', (0.55, 0.42, 0.25), 0.8), tea=plain('tea', (0.11, 0.1, 0.04), 0.9), lamp=plain('lamp', (1.0, 0.93, 0.82), 0.5, glow=14.0), leather=surface('leather', 'brown_leather', 0.4, tint=(0.8, 0.72, 0.66)), linen=plain('linen', (0.55, 0.52, 0.46), 0.9),
        marble_top=surface('marble_top', 'ambientcg/Marble012', 1.3, tint=(1.45, 1.42, 1.33), rough_add=-0.15, bump=0.3), beech=surface('beech', 'american_walnut_veneer', 0.6, tint=(0.55, 0.42, 0.34), rough_add=-0.12), cane=surface('cane', 'oak_veneer_01', 0.5, tint=(1.0, 0.86, 0.62)),
        menu=printed('menu', 'menu.png'), frame=plain('frame', (0.03, 0.028, 0.026), 0.4), pane=plain('inside of the panes', (0.14, 0.145, 0.14), 0.5),
    )
    labels = [printed(f'label{i}', 'labels.png', (i % 4 / 4 + 0.004, i // 4 / 2 + 0.006, (i % 4 + 1) / 4 - 0.004, (i // 4 + 1) / 2 - 0.006)) for i in range(8)]
    art = [printed(f'art{i}', 'art.png', (i / 3 + 0.004, 0.008, (i + 1) / 3 - 0.004, 0.992), rough=0.35) for i in range(3)]
    return m, labels, art


def cafe(b):
    """A neighbourhood coffee shop: white walls and timber, a tiled bar at the back, two-seat tables."""
    hw, d, rh, R = b.rw / 2, b.depth, b.rh, b.rng
    m, labels, art = cafe_materials()

    # the shell
    b.wall('back', [(-hw, d, 0), (hw, d, 0), (hw, d, rh), (-hw, d, rh)], m['white'])
    b.item = 'cafe_brick'
    x = -hw + 0.008  # before the wall it covers
    b.wall('left', [(x, 0, 0), (x, d, 0), (x, d, rh), (x, 0, rh)], m['brick'])
    b.item = 'shell'
    b.wall('right', [(hw, d, 0), (hw, 0, 0), (hw, 0, rh), (hw, d, rh)], m['white'])
    b.wall('ceil', [(-hw, 0, rh), (-hw, d, rh), (hw, d, rh), (hw, 0, rh)], m['ceil'])
    b.wall('floor', [(-hw, 0, 0), (hw, 0, 0), (hw, d, 0), (-hw, d, 0)], m['floor'])
    for g, r in (('back', ((-hw, hw), (d - 0.018, d))), ('right', ((hw - 0.018, hw), (0, d)))):
        b.box(g, *r, (0, 0.14), m['white'], bevel=0.005)
    b.item = 'street_wall'
    street_wall(b, m['white'], m['pane'])
    b.item = 'cafe_back_bar'
    # the back bar: tiles, a run of cupboards under a counter, shelves
    b.box('back', (-hw, hw), (d - 0.012, d), (0.92, 2.25), m['tile'], bevel=0)
    b.box('back', (-2.4, 2.2), (d - 0.58, d - 0.01), (0.08, 0.88), m['oak_up'], bevel=0.002)
    for i in range(8):
        x = -2.4 + i * 0.575
        b.box('back', (x + 0.006, x + 0.569), (d - 0.602, d - 0.58), (0.1, 0.87), m['oak_up'], bevel=0.003)
        b.tube('back', [(x + 0.2, d - 0.618, 0.8), (x + 0.285, d - 0.622, 0.8), (x + 0.37, d - 0.618, 0.8)], 0.006, m['black'])
    b.box('back', (-2.42, 2.22), (d - 0.62, d), (0.88, 0.92), m['marble'])
    for z, x0 in ((1.42, -0.98), (1.86, -2.2)):  # none low over the machine
        b.box('back', (x0, 2.0), (d - 0.27, d - 0.012), (z, z + 0.035), m['oak'])
        for x in (-1.9, -0.6, 0.6, 1.75)[int(z < 1.6):]:
            b.tube('back', [(x, d - 0.02, z - 0.12), (x, d - 0.02, z - 0.005), (x, d - 0.24, z - 0.005)], 0.007, m['black'])
        x = x0 + 0.08
        while x < 1.9:
            kind = R.choice(('mugs', 'bags', 'bags', 'jars', 'gap', 'plant', 'plates') if z < 1.6 else ('bags', 'jars', 'mugs', 'plant', 'gap', 'bags'))
            s = z + 0.036
            if kind == 'mugs':
                for k in range(R.randint(3, 5)):
                    for up in range(R.choice((1, 2))):
                        mug(b, 'back', (x + 0.05 + R.uniform(-0.006, 0.006), d - R.uniform(0.12, 0.17), s + up * 0.082), m[R.choice(('china', 'china', 'china2'))], turn=R.uniform(-0.6, 0.6))
                    x += 0.115
            elif kind == 'bags':
                lab = R.choice(labels)
                for k in range(R.randint(3, 6)):
                    if R.random() < 0.3: lab = R.choice(labels)
                    coffee_bag(b, 'back', (x + 0.05, d - R.uniform(0.12, 0.16), s), lab, m, turn=R.uniform(-0.12, 0.12))
                    x += R.uniform(0.103, 0.118)
            elif kind == 'jars':
                for k in range(R.randint(2, 4)):
                    r = R.uniform(0.045, 0.062)
                    jar(b, 'back', (x + r, d - 0.14, s), r, R.uniform(0.14, 0.24), m[R.choice(('beans', 'beans', 'oats', 'tea'))], m)
                    x += 2 * r + 0.03
            elif kind == 'plates':
                for k in range(R.randint(6, 11)):
                    saucer(b, 'back', (x + 0.1, d - 0.14, s + k * 0.011), m['china'], r=0.1)
                x += 0.22
            elif kind == 'plant':
                b.lathe('back', (x + 0.08, d - 0.15, s), [(0, 0), (0.055, 0), (0.07, 0.11), (0.064, 0.11), (0.058, 0.09), (0, 0.09)], m[R.choice(('china', 'kraft'))])
                b.model('back', 'calathea_orbifolia_01', (x + 0.08, d - 0.15, s + 0.08), turn=R.uniform(0, 6), scale=0.32, only='_' + R.choice('abc'))
                x += 0.24
            x += R.uniform(0.04, 0.14)
    b.item = 'cafe_menu'
    # the menu over it, three lamps along its top
    b.box('back', (-1.55, 1.55), (d - 0.035, d), (2.42, 3.58), m['frame'], bevel=0.006)
    b.box('back', (-1.51, 1.51), (d - 0.04, d - 0.03), (2.46, 3.54), m['frame'], bevel=0, front=m['menu'])
    for x in (-1.0, 0.0, 1.0):
        b.spot((x, d - 1.0, rh - 0.25), (x, d, 2.9), 80, 80)
    b.item = 'cafe_back_bar'
    # what stands on the back counter
    espresso_machine(b, 'back', -1.45, d - 0.34, 0.92, m)
    grinder(b, 'back', -0.85, d - 0.3, 0.92, m)
    grinder(b, 'back', -0.6, d - 0.3, 0.92, m)
    b.model('back', 'jug_01', (-2.12, d - 0.3, 0.92), turn=0.6)
    b.model('back', 'wooden_bowl_01', (1.35, d - 0.32, 0.92))
    b.model('back', 'pot_enamel_01', (1.75, d - 0.3, 0.92), turn=2.0)
    for i in range(4):
        jar(b, 'back', (-0.2 + i * 0.16, d - 0.22, 0.92), 0.058, 0.2, m[('beans', 'beans', 'oats', 'tea')[i]], m)
    for i in range(8):
        mug(b, 'back', (0.6 + i % 4 * 0.1, d - 0.36 + i // 4 * 0.1, 0.92), m['china'], turn=R.uniform(0, 6))
    b.item = 'cafe_prints_left'
    # left: brick, prints; right: a shelf wall
    for y, i, w, h in ((1.35, 0, 0.62, 0.86), (2.35, 2, 0.62, 0.86), (3.55, 1, 0.62, 0.86)):
        z = 1.45
        o = b.box('left', (-w / 2, w / 2), (-0.014, 0.014), (-h / 2, h / 2), m['frame'], bevel=0.003)
        q = b.box('left', (-w / 2 + 0.022, w / 2 - 0.022), (-0.004, 0.004), (-h / 2 + 0.022, h / 2 - 0.022), m['linen'], bevel=0, front=art[i])
        for k, e in ((o, 0.014), (q, 0.027)):
            k.location = (-hw + e, y, z + h / 2)
            k.rotation_euler = (0, 0, math.pi / 2)
    b.item = 'cafe_shelves'
    for y0, y1, z in ((1.0, 2.8, 1.5), (1.0, 2.8, 1.95), (3.0, 4.6, 1.72)):
        b.box('right', (hw - 0.24, hw), (y0, y1), (z, z + 0.035), m['oak_up'])
        y = y0 + 0.08
        while y < y1 - 0.12:
            k = R.choice(('book', 'book', 'plant', 'mug', 'gap', 'bag', 'vase'))
            if k == 'book':
                for _ in range(R.randint(4, 9)):
                    t, h = R.uniform(0.014, 0.034), R.uniform(0.18, 0.25)
                    b.box('right', (hw - 0.19, hw - 0.04), (y, y + t), (z + 0.036, z + 0.036 + h), plain('spine', (lambda k, q: [k * v for v in q])(R.uniform(0.35, 1.0), R.choice(((.62, .56, .45), (.1, .15, .2), (.32, .07, .05), (.09, .13, .09), (.05, .05, .055), (.45, .3, .12), (.6, .58, .54)))), 0.65), bevel=0.0015)
                    y += t + 0.001
            elif k == 'plant':
                b.model('right', R.choice(('calathea_orbifolia_01',)), (hw - 0.12, y + 0.08, z + 0.1), turn=R.uniform(0, 6), scale=0.34, only='_' + R.choice('abc'))
                b.lathe('right', (hw - 0.12, y + 0.08, z + 0.036), [(0, 0), (0.05, 0), (0.066, 0.1), (0.06, 0.1), (0.055, 0.085), (0, 0.085)], m[R.choice(('china', 'kraft', 'china2'))])
                y += 0.2
            elif k == 'mug':
                mug(b, 'right', (hw - 0.12, y + 0.05, z + 0.036), m['china2'], turn=R.uniform(0, 6)); y += 0.13
            elif k == 'bag':
                coffee_bag(b, 'right', (hw - 0.12, y + 0.05, z + 0.036), R.choice(labels), m, turn=-math.pi / 2 + R.uniform(-.2, .2)); y += 0.11
            elif k == 'vase':
                b.model('right', 'ceramic_vase_03', (hw - 0.12, y + 0.06, z + 0.036), turn=R.uniform(0, 6), scale=0.75); y += 0.14
            y += R.uniform(0.03, 0.12)
    b.item = 'cafe_panelling'
    for i in range(24):
        y = 0.0 + i * 0.2
        b.box('right', (hw - 0.03, hw), (y + 0.003, y + 0.197), (0.0, 1.12), m['oak_up'], bevel=0.004)
    b.box('right', (hw - 0.055, hw), (0.0, 4.8), (1.12, 1.15), m['oak'], bevel=0.005)
    b.item = 'cafe_bench'
    y0, y1 = CAFE['solid'][2][2:4]  # it ends short of the bar's: the barista goes behind the bar there
    b.box('near', (hw - 0.5, hw - 0.03), (y0, y1), (0.40, 0.44), m['oak'], bevel=0.006)
    for y in (y0 + 0.07, (y0 + y1) / 2, y1 - 0.07):
        b.box('near', (hw - 0.47, hw - 0.03), (y - 0.02, y + 0.02), (0.0, 0.40), m['oak_up'])
    for i in range(3):
        long = (y1 - y0 - 0.05) / 3
        y = y0 + 0.03 + i * long
        b.box('near', (hw - 0.49, hw - 0.05), (y, y + long - 0.015), (0.44, 0.52), m['leather'], bevel=0.03)
        b.box('near', (hw - 0.12, hw - 0.035), (y, y + long - 0.015), (0.56, 0.98), m['leather'], bevel=0.035)
    b.item = 'cafe_prints_right'
    for y, i, w, h, z in ((0.62, 1, 0.5, 0.7, 1.62), (3.05, 0, 0.44, 0.62, 2.45), (3.62, 2, 0.44, 0.62, 2.45), (4.19, 1, 0.44, 0.62, 2.45)):
        for q, e, k in ((b.box('right', (-w / 2, w / 2), (-0.014, 0.014), (-h / 2, h / 2), m['oak'], bevel=0.003), 0.014, 0), (b.box('right', (-w / 2 + 0.02, w / 2 - 0.02), (-0.004, 0.004), (-h / 2 + 0.02, h / 2 - 0.02), m['linen'], bevel=0, front=art[i]), 0.027, 1)):
            q.location = (hw - e, y, z + h / 2)
            q.rotation_euler = (0, 0, -math.pi / 2)
    b.item = 'cafe_wall_lamps'
    for y in (1.75, 5.0):
        b.lathe('near', (hw - 0.1, y, 2.3), [(0, 0.0), (0.05, 0.02), (0.075, 0.07), (0.075, 0.1), (0.05, 0.15), (0, 0.17)], m['lamp'])
        b.tube('near', [(hw - 0.01, y, 2.28), (hw - 0.06, y, 2.26), (hw - 0.1, y, 2.3)], 0.009, m['black'])
        b.spot((hw - 0.2, y, 2.42), (hw, y, 1.2), 14, 160, size=0.08)
    b.item = 'cafe_tracks'
    # ceiling: a lighting track, its heads, a duct
    for x in (-1.3, 1.3):
        b.box('ceil', (x - 0.018, x + 0.018), (0.5, d - 0.7), (rh - 0.035, rh), m['black'], bevel=0.003)
        for y in (1.1, 2.4, 3.7, 5.0):
            b.lathe('ceil', (x, y, rh - 0.17), [(0.0, 0.004), (0.032, 0.004), (0.036, 0.0), (0.036, 0.11), (0.0, 0.115)], m['black'], sides=24)
            b.lathe('ceil', (x, y, rh - 0.168), [(0.0, 0.0), (0.03, 0.0)], m['lamp'], sides=24)
            b.spot((x, y, rh - 0.2), (x + R.uniform(-0.6, 0.6), y + 0.4, 0.7), 120, 95, size=0.16)

    b.item = 'cafe_duct'
    b.tube('near', [(0.0, 0.0, rh - 0.24), (0.0, d * 0.5, rh - 0.24), (0.0, d, rh - 0.24)], 0.17, m['galv'])
    for i in range(12):
        y = 0.3 + i * 0.58
        ring = b.lathe('near', (0.0, y, rh - 0.24), [(0.172, 0.0), (0.182, 0.0), (0.182, 0.03), (0.172, 0.03)], m['galv'], sides=36)
        ring.rotation_euler = (math.pi / 2, 0, 0)
    b.item = 'cafe_beams'
    for y in (1.6, 3.3, 5.0):
        b.box('ceil', (-hw, hw), (y - 0.07, y + 0.07), (rh - 0.09, rh), m['ceil'], bevel=0.006)
    b.item = 'cafe_table'
    # tables and chairs where the record has people sit; a tall plant in the window
    y = d * 0.14
    where = ['card0', 'card1', 'card1', 'near', 'card2']
    for i, (x, y1, r, h) in enumerate(CAFE['tables']):
        g = where[i]
        bistro_table(b, g, x, y1, m, r, h)
        if i == 0:
            b.model(g, 'croissant', (x + 0.16, y1 - 0.12, h + 0.01), turn=0.5, scale=0.8)
            saucer(b, g, (x + 0.16, y1 - 0.12, h), m['china'], r=0.09)
            b.model(g, 'potted_plant_04', (x, y1 + 0.17, h), scale=0.62)
        else:
            b.lathe(g, (x, y1 + 0.2, h), [(0, 0), (0.028, 0), (0.032, 0.09), (0.018, 0.12), (0.022, 0.15)], m['china2'])
    b.item = 'cafe_seat'
    for x, z, h, high, t in CAFE['seats']:
        g, turn = where[int(t)], math.pi - math.radians(h)
        if high > 0.6:
            b.model(g, 'bar_chair_round_01', (x, z, 0.0), turn=turn + R.uniform(-0.3, 0.3))
            continue
        if high < 0.48:  # the others are the bench
            bentwood_chair(b, g, x, z, turn + R.uniform(-0.12, 0.12), m, m['cane'])
        tx, tz, r, top = CAFE['tables'][int(t)]
        k = 0.17 / max(math.hypot(x - tx, z - tz), 1e-3)
        q = (tx + (x - tx) * k + 0.05, tz + (z - tz) * k - 0.07, top)
        if t != 0 or x < tx:
            saucer(b, g, q, m['china'])
            mug(b, g, (*q[:2], top + 0.007), m['china'], turn=R.uniform(0, 6))
    b.item = 'cafe_tree'
    b.plant('card0', 'pachira_aquatica_01', 'b', (2.0, y + 0.05, 0.36), 1.0, 1.15)
    b.lathe('card0', (2.0, y + 0.05, 0.0), [(0, 0), (0.15, 0), (0.2, 0.36), (0.215, 0.4), (0.2, 0.4), (0.185, 0.37), (0, 0.37)], m['china'])
    b.item = 'cafe_bar'
    # the bar: oak boards, a stone top, the machine, the till, the food under glass
    y0, y1 = d * 0.68, d * 0.68 + 0.68
    b.box('card2', (-2.1, 1.75), (y0 + 0.03, y1), (0.1, 1.02), m['oak_up'], bevel=0.003)
    b.box('card2', (-2.06, 1.71), (y0 + 0.07, y1), (0.0, 0.1), m['black'], bevel=0.002)
    for i in range(26):
        x = -2.1 + i * 0.148
        b.box('card2', (x + 0.003, x + 0.145), (y0 + 0.012, y0 + 0.034), (0.1, 1.02), m['oak_up'], bevel=0.004)
    b.box('card2', (-2.16, 1.81), (y0 - 0.05, y1 + 0.02), (1.02, 1.06), m['marble'], bevel=0.006)
    for i in range(3):
        mug(b, 'card2', (-0.86 + i * 0.11, y0 + 0.2 + i % 2 * 0.06, 1.06), m['china'], turn=R.uniform(0, 6))
    b.model('card2', 'potted_plant_04', (-1.98, y0 + 0.3, 1.06), scale=0.75)
    b.lathe('card2', (-1.45, y0 + 0.16, 1.06), [(0, 0), (0.035, 0), (0.038, 0.1), (0.03, 0.115), (0.03, 0.13), (0, 0.135)], m['steel'])
    b.lathe('card2', (-1.3, y0 + 0.2, 1.06), [(0, 0), (0.04, 0), (0.045, 0.05), (0.04, 0.052), (0, 0.045)], m['china2'])
    # the case: glass, two shelves, bread and cakes
    cx0, cx1, cy0, cy1, z = -0.45, 0.62, y0 + 0.04, y0 + 0.5, 1.06
    b.box('card2', (cx0, cx1), (cy0, cy1), (z, z + 0.05), m['steel'], bevel=0.006)
    for zz in (z + 0.19, z + 0.36):
        b.box('card2', (cx0 + 0.01, cx1 - 0.01), (cy0 + 0.05, cy1), (zz, zz + 0.012), m['oak'] if zz < z + 0.3 else m['steel'], bevel=0.002)
    b.box('card2', (cx0, cx1), (cy0, cy0 + 0.006), (z + 0.05, z + 0.5), m['glass'], bevel=0)
    for x in (cx0, cx1 - 0.014):
        b.box('card2', (x, x + 0.014), (cy0, cy0 + 0.014), (z + 0.05, z + 0.5), m['steel'], bevel=0.002)
    b.box('card2', (cx0, cx1), (cy0, cy1), (z + 0.5, z + 0.515), m['steel'], bevel=0.003)
    b.box('card2', (cx0 + 0.03, cx1 - 0.03), (cy0 + 0.02, cy0 + 0.035), (z + 0.488, z + 0.499), m['lamp'], bevel=0)
    for i in range(5):
        b.model('card2', 'croissant', (cx0 + 0.12 + i * 0.2, cy0 + 0.2, z + 0.05), turn=R.uniform(-0.5, 0.5), scale=0.9)
        b.model('card2', 'croissant', (cx0 + 0.16 + i * 0.19, cy0 + 0.18, z + 0.202), turn=R.uniform(-0.6, 0.6), scale=0.82)
    for i in range(3):
        b.model('card2', 'carrot_cake', (cx0 + 0.2 + i * 0.33, cy0 + 0.24, z + 0.372), turn=i * 1.3, scale=0.85)
    b.model('card2', 'CashRegister_01', (1.2, y0 + 0.36, 1.06), turn=math.pi, scale=0.72)
    b.model('card2', 'wooden_cutting_board', (-0.72, y0 + 0.3, 1.06), turn=1.3, scale=0.8)
    for i in range(3):
        coffee_bag(b, 'card2', (0.75 + i * 0.105, y0 + 0.13, 1.06), labels[(i * 3 + 1) % 8], m, turn=R.uniform(-0.15, 0.15))
    b.item = 'cafe_pendants'
    for x in (-1.45, -0.2, 1.05):
        b.model('card2', 'hanging_industrial_lamp', (x, y0 + 0.25, rh), scale=0.85, stand=False)
        b.lathe('card2', (x, y0 + 0.25, rh - 1.36 * 0.85 + 0.03), [(0, 0), (0.05, 0.01), (0.058, 0.05), (0.03, 0.1), (0, 0.11)], m['lamp'], sides=28)
        b.spot((x, y0 + 0.25, rh - 1.2), (x, y0 + 0.2, 0), 60, 130, size=0.2)
    # the room's soft light: what the lamps' pools leave on the walls
    b.add_area_light((0.0, d * 0.5, rh - 0.3), 4.2, 5.6, 420.0)


def load_rooms(name):
    """The rooms of a file beside this one: its `rooms(ctx)` is given this file's own helpers. None if the file is not there."""
    path = os.path.join(HERE, f'{name}.py')
    if not os.path.exists(path):
        return {}
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rooms(types.SimpleNamespace(**globals()))


ROOMS = {18: (cafe, SHOP)}
for name in ('furnished_rooms_homes', 'furnished_rooms_work'):
    ROOMS.update(load_rooms(name))


def bake_shading(sc, folder, card):
    """v1's colour with the room's own light in it: the lamps' irradiance over the face's mean, to the
    0.6 (its shadows and pools, half kept: the game lights the room again), and what the surface mirrors."""
    lum = lambda a: a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    get = lambda n: v1.load_exr_top_down(os.path.join(folder, f'{n}.exr'))[..., :3]
    irr, spec = lum(get('dd') + get('di')), get('gs')
    a = np.clip(v1.load_exr_top_down(os.path.join(folder, 'alpha.exr'))[..., 0], 0, 1)
    ok = a > 0.5 if card else np.ones_like(a, bool)
    mean = max(float(irr[ok].mean()) if ok.any() else 1.0, 1e-4)
    un = np.maximum(a, 0.04)[..., None] if card else 1.0
    shade = np.clip(irr / (un[..., 0] if card else 1.0) / mean, 0.03, 2.2) ** 0.6
    return shade, np.minimum(spec / un / (mean * 1.6), 0.6)


def capture(sc, *a, **k):
    """v1's capture, its occlusion taken back out and the baked light put in."""
    folder = a[1]
    c, n = v1.capture_ortho_face(sc, *a, **k)
    card = k.get('is_card', False)
    ao = np.clip(v1.load_exr_top_down(os.path.join(folder, 'ao.exr'))[..., 0], 0, 1)
    al = np.clip(v1.load_exr_top_down(os.path.join(folder, 'alpha.exr'))[..., 0], 0, 1)
    emit = np.clip(v1.load_exr_top_down(os.path.join(folder, 'emit.exr'))[..., 0], 0, 1)
    if card:
        ao = np.where(al > 0.04, np.clip(ao / np.maximum(al, 0.04), 0, 1), 1)
    else:
        ao = v1.gaussian_blur_2d(ao, sigma=1.1)
    term = 0.44 + 0.56 * ao
    term = np.where(emit > 0.25, 0.85 + 0.15 * term, term)
    shade, spec = bake_shading(sc, folder, card)
    shade = np.where(emit > 0.25, 1.0, shade)
    if k.get('flip_h'):
        term, shade, spec = term[:, ::-1], shade[:, ::-1], spec[:, ::-1]
    s = c[..., :3].astype(np.float32) / 255
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4) / term[..., None]
    out = np.maximum(lin * shade[..., None] + spec, 0)
    top = np.maximum(out.max(-1, keepdims=True), 1e-4)  # a lamp's pool on a white ceiling rolls off to 0.92, or it is a disc cut out of paper
    out *= np.where(top > 0.6, 0.6 + 0.32 * (1 - np.exp(-(top - 0.6) / 0.32)), top) / top
    if card:
        out = v1.dilate_rgb(out, c[..., 3] > 30, passes=18)
    c = c.copy()
    c[..., :3] = np.rint(v1.srgb_encode(out) * 255).astype(np.uint8)
    return c, n


def bake(b, sc, out, room, only=None):
    hw, d, rh = b.rw / 2, b.depth, b.rh
    cam = bpy.data.objects.new('ortho', bpy.data.cameras.new('ortho'))
    sc.collection.objects.link(cam)
    faces = [
        ('back', (0, 0.02, rh / 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), b.rw, rh, (1, 0, 0), (0, 0, 1), (0, -1, 0), False),
        ('left', (hw - 0.02, d / 2, rh / 2), (0, 1, 0), (0, 0, 1), (1, 0, 0), d, rh, (0, 1, 0), (0, 0, 1), (1, 0, 0), False),
        ('right', (-hw + 0.02, d / 2, rh / 2), (0, -1, 0), (0, 0, 1), (-1, 0, 0), d, rh, (0, 1, 0), (0, 0, 1), (-1, 0, 0), True),
        ('ceil', (0, d / 2, 0.02), (1, 0, 0), (0, -1, 0), (0, 0, -1), b.rw, d, (1, 0, 0), (0, -1, 0), (0, 0, -1), False),
        ('floor', (0, d / 2, rh - 0.02), (-1, 0, 0), (0, -1, 0), (0, 0, 1), b.rw, d, (1, 0, 0), (0, -1, 0), (0, 0, 1), True),
    ] + [(f'card{i}', (0, 0, rh / 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), b.rw, rh, (1, 0, 0), (0, 0, 1), (0, -1, 0), False) for i in range(3)]
    got = {}
    with tempfile.TemporaryDirectory() as td:
        fo = v1.setup_room_compositor(sc, td)
        vl = sc.view_layers[0]
        vl.use_pass_glossy_direct = vl.use_pass_glossy_indirect = vl.use_pass_glossy_color = True
        tree = sc.compositing_node_group
        rl = next(n for n in tree.nodes if n.type == 'R_LAYERS')
        add, mul = (tree.nodes.new('ShaderNodeMix') for _ in range(2))
        for q, op in ((add, 'ADD'), (mul, 'MULTIPLY')):
            q.data_type, q.blend_type = 'RGBA', op
            q.inputs[0].default_value = 1.0
        i = lambda q: [s for s in q.inputs if s.type == 'RGBA']
        o = lambda q: next(s for s in q.outputs if s.type == 'RGBA')
        tree.links.new(rl.outputs['Glossy Direct'], i(add)[0])
        tree.links.new(rl.outputs['Glossy Indirect'], i(add)[1])
        tree.links.new(o(add), i(mul)[0])
        tree.links.new(rl.outputs['Glossy Color'], i(mul)[1])
        fo.file_output_items.new('RGBA', 'gs')
        tree.links.new(o(mul), fo.inputs['gs'])
        sc.render.compositor_device = 'CPU'
        vl.cycles.denoising_store_passes = True
        for q in ('dd', 'di', 'gs', 'ao'):
            src = fo.inputs[q].links[0].from_socket
            dn = tree.nodes.new('CompositorNodeDenoise')
            tree.links.new(src, dn.inputs['Image'])
            tree.links.new(rl.outputs['Denoising Albedo'], dn.inputs['Albedo'])
            tree.links.new(rl.outputs['Denoising Normal'], dn.inputs['Normal'])
            tree.links.new(dn.outputs[0], fo.inputs[q])
        for ob in b.groups['near']:
            ob.hide_render = True
        for name, loc, r, u, bk, sw, sh, tu, bu, nf, flip in faces:
            if only and name not in only:
                continue
            t = time.time()
            v1.set_camera_visibility(b, [name], cards_cast_shadows=True)
            for obs in b.groups.values():  # hidden from this camera, still in every mirror and shadow
                for ob in obs:
                    ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = True
            got[name] = capture(sc, cam, td, loc=loc, cam_right=r, cam_up=u, cam_back=bk, span_w=sw, span_h=sh, t_u=tu, b_up=bu, n_face=nf, flip_h=flip, is_card=name.startswith('card'))
            print(f'[room {room}] {name}: {time.time() - t:.1f} s', flush=True)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f'part_{room:02d}_{"-".join(got)}.npz'), **{f'{k}_{q}': v[i] for k, v in got.items() for i, q in enumerate('cn')})
    parts = {}
    for f in os.listdir(out):
        if f.startswith(f'part_{room:02d}_'):
            with np.load(os.path.join(out, f)) as z:
                parts.update({k: z[k] for k in z.files})
    if len(parts) < 16:
        return
    got = {f[0]: (parts[f[0] + '_c'], parts[f[0] + '_n']) for f in faces}
    for i, s in ((0, 'c'), (1, 'n')):
        v1.write_png_rgba(os.path.join(out, f'room_{room:02d}_{s}0.png'), v1.pack_quadrants(*(got[k][i] for k in ('back', 'left', 'right', 'ceil'))))
        v1.write_png_rgba(os.path.join(out, f'room_{room:02d}_{s}1.png'), v1.pack_quadrants(*(got[k][i] for k in ('floor', 'card0', 'card1', 'card2'))))


def view(b, sc, path):
    """The same room straight from the street, the measure the pictures are held to."""
    cam = bpy.data.objects.new('street', bpy.data.cameras.new('street'))
    sc.collection.objects.link(cam)
    cam.location = (0.0, -3.0, 1.62)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    cam.data.sensor_width, cam.data.lens = 36, 36 * 3.0 / 4.2
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = 1000, 720
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.exposure = 0.0
    sc.world = bpy.data.worlds.new('street')
    sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.05
    sc.cycles.use_denoising, sc.cycles.denoising_use_gpu = True, False
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    a = sys.argv[sys.argv.index('--') + 1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    room, out = int(opt('--room', '18')), opt('--out', None)
    q = int(opt('--quad', '512'))
    v1.ATLAS_QUAD_SIZE = q
    v1.load_exr_top_down.__defaults__ = (q,)
    sc = v1.reset_scene(use_gpu=False, samples=int(opt('--samples', '48')))
    sc.render.threads_mode, sc.render.threads = 'FIXED', int(opt('--threads', '8'))
    sc.render.use_persistent_data = True
    build, size = ROOMS[room]
    t = time.time()
    b = Room(seed=room, **size)
    build(b)
    print(f'[room {room}] built in {time.time() - t:.1f} s: {sum(len(v) for v in b.groups.values())} objects, {sum(len(o.data.polygons) for v in b.groups.values() for o in v if o.type == "MESH")} faces', flush=True)
    if '--view' in a:
        view(b, sc, os.path.join(out, f'room_{room:02d}_view.png'))
    if '--no-bake' not in a:
        bake(b, sc, out, room, set(opt('--faces', '').split(',')) - {''})


if __name__ == '__main__':
    main()
